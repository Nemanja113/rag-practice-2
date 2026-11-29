"""
Оценка качества поиска по золотому набору вопросов.

Скрипт берёт вопросы из файла gold.csv, где для каждого вопроса указан doc_id
документа с правильным ответом. Для каждого вопроса делается поиск, и скрипт
проверяет, есть ли правильный документ среди найденных. Recall@3 показывает,
для какой части вопросов правильный документ попал в первые три результата,
а MRR показывает, насколько высоко он стоит. Запуская скрипт для разных
размеров чанка и режимов поиска, я сравнивал их между собой.

Запуск:

docker compose exec py python /app/03-вопрос-ответ-ui/evaluate.py --chunk-size 500 --mode dense
docker compose exec py python /app/03-вопрос-ответ-ui/evaluate.py --chunk-size 500 --mode bm25
docker compose exec py python /app/03-вопрос-ответ-ui/evaluate.py --chunk-size 500 --mode hybrid
"""
import argparse
import csv

from retrieve import MODES, search


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunk-size", type=int, required=True)
    ap.add_argument("--mode", choices=MODES, default="hybrid")
    ap.add_argument("--gold", default="/app/documents/gold.csv")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--recall-at", type=int, default=3)
    args = ap.parse_args()

    with open(args.gold, encoding="utf-8") as f:
        gold = list(csv.DictReader(f))

    hits, mrr = 0, 0.0
    for g in gold:
        res = search(g["question"], args.chunk_size, args.k, args.mode)
        got = [h.payload["doc_id"] for h in res]
        want = int(g["doc_id"])
        if want in got[:args.recall_at]:
            hits += 1
        rank = next((i + 1 for i, d in enumerate(got) if d == want), None)
        if rank:
            mrr += 1.0 / rank
        mark = "+" if rank == 1 else ("~" if rank else "-")   
        print(f"{mark} Q: {g['question'][:55]:<55} gold={want} top-{args.k}={got}")

    n = len(gold)
    print(f"\nchunk_size={args.chunk_size}, mode={args.mode}: "
          f"recall@{args.recall_at} = {hits}/{n} = {hits / n:.2f}, "
          f"MRR = {mrr / n:.3f}")


if __name__ == "__main__":
    main()
