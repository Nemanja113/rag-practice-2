"""
Поиск чанков в Qdrant по вопросу.

Вопрос превращается в два вектора, dense через Ollama и sparse через bm25.py,
и по ним в Qdrant ищутся самые подходящие чанки. Поиск работает в трёх режимах.
Режим dense ищет по смыслу, режим bm25 ищет по точным словам, а гибридный
режим берёт результаты обоих и объединяет их методом RRF. Функцию search
из этого файла используют также ask.py, evaluate.py и app.py.

Запуск:

docker compose exec py python /app/03-вопрос-ответ-ui/retrieve.py --chunk-size 500 --mode dense "Какой максимальный срок испытания при приеме на работу?"
docker compose exec py python /app/03-вопрос-ответ-ui/retrieve.py --chunk-size 500 --mode bm25 "Какой максимальный срок испытания при приеме на работу?"
docker compose exec py python /app/03-вопрос-ответ-ui/retrieve.py --chunk-size 500 --mode hybrid "Какой максимальный срок испытания при приеме на работу?"
"""
import argparse
import sys

import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Fusion, FusionQuery, Prefetch, SparseVector

sys.path.append("/app/02-чанки-эмбеддинги-векторы")  
from bm25 import query_vector  # type: ignore  # noqa: E402

QDRANT_URL = "http://qdrant:6333"
OLLAMA_URL = "http://ollama:11434"
EMBED_MODEL = "paraphrase-multilingual" 
MODES = ("dense", "bm25", "hybrid")


def embed(text):
    r = requests.post(f"{OLLAMA_URL}/api/embed",
                      json={"model": EMBED_MODEL, "input": [text]}, timeout=120)
    r.raise_for_status()
    return r.json()["embeddings"][0]


def search(question, chunk_size, k=3, mode="hybrid"):
    qd = QdrantClient(url=QDRANT_URL)
    coll = f"chunks_{chunk_size}"
    dense_q = embed(question)
    indices, values = query_vector(question)
    sparse_q = SparseVector(indices=indices, values=values)

    if mode == "dense":
        return qd.query_points(coll, query=dense_q, using="dense", limit=k).points
    if mode == "bm25":
        return qd.query_points(coll, query=sparse_q, using="bm25", limit=k).points
    return qd.query_points(
        coll,
        prefetch=[Prefetch(query=dense_q, using="dense", limit=k * 4),
                  Prefetch(query=sparse_q, using="bm25", limit=k * 4)],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=k,
    ).points


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunk-size", type=int, required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--mode", choices=MODES, default="hybrid")
    ap.add_argument("question")
    args = ap.parse_args()

    hits = search(args.question, args.chunk_size, args.k, args.mode)

    print(f"Вопрос: {args.question}  (режим {args.mode}, chunks_{args.chunk_size})\n")
    for h in hits:
        p = h.payload
        print(f"doc_id={p['doc_id']}  chunk_id={h.id}  score={h.score:.3f}")
        print("  " + p["chunk_text"][:180].replace("\n", " "))
        print()


if __name__ == "__main__":
    main()
