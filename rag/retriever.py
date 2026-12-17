"""Retriever: Chroma + BM25 + RRF + cross-encoder reranker."""
import json
import re
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

CORPUS_PATH = Path(__file__).parent.parent / "data" / "python_corpus.jsonl"

STOPWORDS = set(["is","a","an","the","what","how","why","when","where",
                 "in","on","of","to","for","and","or","do","does","can",
                 "you","i","we","it","this","that","with","by","from",
                 "are","was","were","be","been","as","at"])

def tokenize(text):
    tokens = re.findall(r"\w+", text.lower())
    return [t for t in tokens if t not in STOPWORDS]

corpus_rows, corpus_texts = [], []
with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        corpus_rows.append(row)
        corpus_texts.append(row.get('question', '') + " " + row['text'])

bm25 = BM25Okapi([tokenize(t) for t in corpus_texts])

# In-memory for HF - rebuild at startup, no chroma_db folder
client = chromadb.Client()
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_or_create_collection(name="python_qa", embedding_function=ef)

if collection.count() == 0:
    ids, docs, metas = [], [], []
    for i, row in enumerate(corpus_rows):
        ids.append(row.get('id', f"id_{i}"))
        docs.append(row['text'])
        metas.append({"question": row.get('question', row['text'][:100]),
                      "topic": row.get('topic', 'python')})
    collection.add(ids=ids, documents=docs, metadatas=metas)

reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def hybrid_search(query, top_k=5):
    res = collection.query(query_texts=[query], n_results=10)
    chroma_ids = []
    for meta in res['metadatas'][0]:
        for idx, row in enumerate(corpus_rows):
            if row.get('question') == meta.get('question'):
                chroma_ids.append(idx)
                break

    scores = bm25.get_scores(tokenize(query))
    bm25_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:10]

    rrf = {}
    for rank, idx in enumerate(chroma_ids):
        rrf[idx] = rrf.get(idx, 0) + 1 / (60 + rank + 1)
    for rank, idx in enumerate(bm25_ids):
        rrf[idx] = rrf.get(idx, 0) + 1 / (60 + rank + 1)
    fused = sorted(rrf, key=lambda x: rrf[x], reverse=True)[:10]

    pairs = [[query, corpus_rows[i]['question'] + " " + corpus_rows[i]['text']] for i in fused]
    rerank_scores = reranker.predict(pairs)
    reranked = sorted(zip(fused, rerank_scores), key=lambda x: x[1], reverse=True)[:top_k]

    # Return dicts for agent
    results = []
    for idx, score in reranked:
        row = corpus_rows[idx]
        results.append({"id": row.get('id', f"id_{idx}"), "text": row['text'],
                        "question": row.get('question',''), "topic": row.get('topic','python'),
                        "score": float(score)})
    return results

def get_retriever():
    # For compatibility with app.py - retriever is already loaded on import
    return None