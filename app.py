import re
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pymongo import MongoClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MONGO_URI = "mongodb://localhost:27017"
MONGO_DB = "stories_new"
MONGO_COLLECTION = "stories_new"
MIN_WORDS = 100
TOP_NGRAMS = 12
TOP_WORDS = 10
TOP_SENTENCES = 3


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):
    parts = re.split(r'(?<=[.!?…])\s+|(?<=[.!?…][»”\"])\s+|[\r\n]+', text)
    return [s for part in parts if len(re.findall(r"\b[а-я]+\b", normalize(s := part.strip().lstrip('\ufeff')))) >= 4]



STYLE_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
STYLE_BOUNDARY_RE = re.compile(r'([.!?…]+[»”"’\')\]]*)(?=\s|$)|[\r\n]+')
DIALOGUE_LINE_RE = re.compile(r'^\s*(?:[—–]|-(?=\s))')


def style_sentences(text):
    parts = STYLE_BOUNDARY_RE.split(text)
    result = []
    for i in range(0, len(parts), 2):
        part = parts[i]
        if i + 1 < len(parts) and parts[i + 1]:
            part += parts[i + 1]
        part = part.strip().lstrip('\ufeff').strip()
        if STYLE_WORD_RE.search(part):
            result.append(part)
    return result


def stylometry(text):
    words = STYLE_WORD_RE.findall(text)
    normalized_words = [w.lower().replace('ё', 'е') for w in words]
    sentences = style_sentences(text)
    word_count, sentence_count = len(words), len(sentences)
    dialogue_words = sum(len(STYLE_WORD_RE.findall(line))
                         for line in text.lstrip('\ufeff').splitlines()
                         if DIALOGUE_LINE_RE.match(line))
    questions = sum(bool(re.search(r'[.!?…]*\?[.!?…]*[»”"’\')\]]*$', s))
                    for s in sentences)

    return {
        'word_count': word_count,
        'sentence_count': sentence_count,
        'avg_sentence_words': word_count / sentence_count if sentence_count else None,
        'avg_word_length': sum(map(len, words)) / word_count if word_count else None,
        'dialogue_percent': 100 * dialogue_words / word_count if word_count else None,
        'lexical_diversity_percent': 100 * len(set(normalized_words)) / word_count if word_count else None,
        'question_percent': 100 * questions / sentence_count if sentence_count else None,
    }


def build_index(collection):
    stories, texts, raw_texts = [], [], []
    for doc in collection.find({}, {"title": 1, "text": 1, "contest": 1, "author": 1}):
        raw = doc.get("text")
        if not isinstance(raw, str):
            continue
        cleaned = normalize(raw)
        if len(re.findall(r"\b[а-я]+\b", cleaned)) < MIN_WORDS:
            continue
        stories.append({
            "id": str(doc["_id"]),
            "title": doc.get("title") or "Без названия",
            "style": stylometry(raw),
            "contest": doc.get("contest") or "Неизвестен",
            "author": doc.get("author") or "Неизвестен",
        })
        texts.append(cleaned)
        raw_texts.append(raw)

    index = {"stories": stories, "raw_texts": raw_texts,
             "word_counts": [Counter(re.findall(r"\b[а-я]{4,}\b", text)) for text in texts]}
    if len(stories) < 2:
        return {**index, "scores": np.zeros((len(stories), len(stories)))}

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=1,
        max_features=100_000,
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(texts).tocsr()
    scores = cosine_similarity(X)
    np.fill_diagonal(scores, 0.0)
    return {**index, "scores": scores, "X": X, "vectorizer": vectorizer,
            "features": vectorizer.get_feature_names_out()}


def shared_features(index, i, j):
    product = index["X"][i].multiply(index["X"][j]).tocoo()
    weights = {int(k): float(v) for k, v in zip(product.col, product.data) if v > 0}
    total = sum(weights.values())
    top = sorted(weights, key=lambda k: (-weights[k], k))[:TOP_NGRAMS]
    ngrams = [{"ngram": str(index["features"][k]),
               "contribution": weights[k],
               "share_percent": 100 * weights[k] / total} for k in top]


    a, b = index["word_counts"][i], index["word_counts"][j]
    vocabulary = index["vectorizer"].vocabulary_
    analyzer = index["vectorizer"].build_analyzer()
    words = []
    for word in a.keys() & b.keys():
        weight = sum(weights.get(vocabulary.get(g), 0.0) for g in sorted(set(analyzer(word))))
        if weight > 0:
            words.append({"word": word, "count_source": a[word],
                          "count_match": b[word], "feature_weight": weight})
    words.sort(key=lambda w: (-w["feature_weight"], w["word"]))
    return {"ngrams": ngrams, "words": words[:TOP_WORDS],
            "top_ngrams_share_percent": sum(g["share_percent"] for g in ngrams)}


def sentence_vectors(index, i):
    sentences = split_sentences(index["raw_texts"][i])
    if not sentences:
        return sentences, None
    X = index["vectorizer"].transform([normalize(s) for s in sentences])
    return sentences, X


def similar_sentences(source, target):
    a, A = source
    b, B = target
    if A is None or B is None:
        return []
    used_a, used_b, result = set(), set(), []
    for _ in range(TOP_SENTENCES):
        best = (0.0, -1, -1)
        for start in range(0, len(a), 128):
            block = (A[start:start + 128] @ B.T).toarray()
            for k in used_a:
                if start <= k < start + block.shape[0]:
                    block[k - start, :] = -1
            for k in used_b:
                block[:, k] = -1
            r, c = np.unravel_index(block.argmax(), block.shape)
            value = float(block[r, c])
            if value > best[0]:
                best = (value, start + int(r), int(c))
        value, i, j = best
        if value <= 0:
            break
        used_a.add(i)
        used_b.add(j)
        result.append({"source_sentence": a[i], "match_sentence": b[j],
                       "score": round(min(value, 1.0), 4)})
    return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    mongo = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    try:
        mongo.admin.command("ping")
        app.state.collection = mongo[MONGO_DB][MONGO_COLLECTION]
        app.state.index = build_index(app.state.collection)
        print(f"БАЗА ПОДКЛЮЧЕНА. Проиндексировано рассказов: {len(app.state.index['stories'])}")
        yield
    finally:
        mongo.close()


app = FastAPI(lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def get_index():
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")


@app.get("/stories/{story_id}/similar")
def similar(story_id: str, limit: int = Query(5, ge=1, le=100)):
    snapshot = app.state.index
    stories, scores = snapshot["stories"], snapshot["scores"]
    i = next((i for i, s in enumerate(stories) if s["id"] == story_id), None)
    if i is None:
        raise HTTPException(status_code=404, detail="Рассказ не найден в индексе (возможно, в нём меньше 100 слов)")

    ranked = sorted((j for j in range(len(stories)) if j != i),
                    key=lambda j: round(float(scores[i, j]), 4), reverse=True)[:limit]
    matches = []
    if ranked:
        source = sentence_vectors(snapshot, i)
        for j in ranked:
            explanation = shared_features(snapshot, i, j)
            explanation["sentences"] = similar_sentences(source, sentence_vectors(snapshot, j))
            matches.append({"story": stories[j], "score": round(float(scores[i, j]), 4),
                            "explanation": explanation})
    return {"story": stories[i], "similar": matches}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
