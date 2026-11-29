"""
Нарезка текстов на чанки и сохранение векторов в Qdrant.

Скрипт читает тексты документов из MinIO и режет их на чанки нужного
размера с перекрытием в 40 символов. Для каждого чанка считаются два вектора.
Dense-вектор длиной 768 чисел считает модель paraphrase-multilingual
в Ollama, он нужен для поиска по смыслу. Sparse-вектор BM25 считает файл
bm25.py, он нужен для поиска по точным словам. Оба вектора вместе с текстом
чанка и doc_id сохраняются в коллекцию Qdrant с именем chunks_<размер>.
Скрипт запускается три раза, чтобы получить коллекции для размеров
200, 500 и 1000 символов и потом сравнить их.

Запуск:

docker compose exec py python /app/02-чанки-эмбеддинги-векторы/chunk_embed.py --chunk-size 200
docker compose exec py python /app/02-чанки-эмбеддинги-векторы/chunk_embed.py --chunk-size 500
docker compose exec py python /app/02-чанки-эмбеддинги-векторы/chunk_embed.py --chunk-size 1000
"""
import argparse

import requests
from minio import Minio
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, Modifier, PointStruct, SparseVector, SparseVectorParams, VectorParams,
)

from bm25 import doc_vector, tokens

MINIO_HOST = "minio:9000"
ACCESS = "rag_admin"
SECRET = "rag_secret_2026"
BUCKET = "rag"
PREFIX = "text/"
QDRANT_URL = "http://qdrant:6333"
OLLAMA_URL = "http://ollama:11434"
EMBED_MODEL = "paraphrase-multilingual"   
DIM = 768
EMBED_BATCH = 32                        


def chunk(text, size, overlap):
    """Режем текст на чанки фиксированного окна с перекрытием."""
    if len(text) <= size:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            pieces.append(piece)
        start += size - overlap
    return pieces


def embed(texts):
    """Dense-векторы для списка текстов через Ollama (/api/embed)."""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        r = requests.post(f"{OLLAMA_URL}/api/embed",
                          json={"model": EMBED_MODEL, "input": texts[i:i + EMBED_BATCH]},
                          timeout=600)
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])
    return vectors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunk-size", type=int, required=True)
    ap.add_argument("--overlap", type=int, default=40)
    args = ap.parse_args()
    coll = f"chunks_{args.chunk_size}"

    minio = Minio(MINIO_HOST, access_key=ACCESS, secret_key=SECRET, secure=False)
    qdrant = QdrantClient(url=QDRANT_URL)

    if qdrant.collection_exists(coll):
        qdrant.delete_collection(coll)
    qdrant.create_collection(
        coll,
        vectors_config={"dense": VectorParams(size=DIM, distance=Distance.COSINE)},
        sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
    )

    names = [o.object_name for o in minio.list_objects(BUCKET, prefix=PREFIX, recursive=True)
             if o.object_name.endswith(".md")]
    if not names:
        print("[chunk] в MinIO нет текстов — сначала запусти loader.py")
        return

    all_chunks = []                       
    for name in sorted(names):
        doc_id = int(name.split("/")[-1].split("-")[0])
        resp = minio.get_object(BUCKET, name)
        text = resp.read().decode("utf-8")
        resp.close()
        resp.release_conn()
        for i, piece in enumerate(chunk(text, args.chunk_size, args.overlap)):
            all_chunks.append((doc_id, i, piece))

    avg_len = sum(len(tokens(p)) for _, _, p in all_chunks) / len(all_chunks)

    dense_vectors = embed([p for _, _, p in all_chunks])
    points = []
    for next_id, ((doc_id, i, piece), dense) in enumerate(zip(all_chunks, dense_vectors), 1):
        indices, values = doc_vector(piece, avg_len)
        points.append(PointStruct(
            id=next_id,
            vector={
                "dense": dense,
                "bm25": SparseVector(indices=indices, values=values),
            },
            payload={
                "doc_id": doc_id,
                "chunk_index": i,
                "chunk_text": piece,
                "num_chars": len(piece),
            },
        ))

    qdrant.upsert(collection_name=coll, points=points)
    print(f"[chunk] {len(points)} чанков -> Qdrant collection '{coll}'")


if __name__ == "__main__":
    main()
