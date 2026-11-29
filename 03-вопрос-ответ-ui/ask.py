"""
Ответ на вопрос с RAG и без RAG.

В режиме с RAG скрипт сначала находит подходящие чанки через retrieve.py,
собирает из них контекст с номерами документов и отправляет его вместе
с вопросом в модель qwen2.5:1.5b в Ollama. Модель отвечает только по этому
контексту и указывает номер документа. С флагом --no-rag вопрос отправляется
в ту же модель без найденных чанков, чтобы сравнить, как она отвечает
по своей памяти. Длина ответа ограничена, чтобы модель не зацикливалась.

Запуск:
  
docker compose exec py python /app/03-вопрос-ответ-ui/ask.py --chunk-size 500 "Какие расходы работодатель обязан возмещать работнику в командировке?"
docker compose exec py python /app/03-вопрос-ответ-ui/ask.py --chunk-size 500 --no-rag "Какие расходы работодатель обязан возмещать работнику в командировке?"
"""

import argparse

import requests

from retrieve import MODES, OLLAMA_URL, search


def chat(model, prompt):
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "stream": False,
            "options": {"temperature": 0,       
            "num_predict": 300},               
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=600,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def build_prompt(question, hits):
    context = "\n\n".join(
        f"[документ {h.payload['doc_id']}]\n{h.payload['chunk_text']}" for h in hits
    )
    return (
        "Ты помощник по трудовому праву. Отвечай на русском и ТОЛЬКО по контексту ниже. "
        "Сначала ответь на вопрос полным предложением, "
        "а в конце ответа в скобках укажи номер документа, например [документ 2]. "
        "Если в контексте нет ответа — напиши, что не знаешь.\n\n"
        f"Контекст:\n{context}\n\n"
        f"Вопрос: {question}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunk-size", type=int, required=True)
    ap.add_argument("--model", default="qwen2.5:1.5b")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--mode", choices=MODES, default="hybrid")
    ap.add_argument(
        "--no-rag",
        action="store_true",
        help="спросить LLM БЕЗ контекста (чистая модель)",
    )
    ap.add_argument("question")
    args = ap.parse_args()

    if args.no_rag:
        print(f"=== БЕЗ RAG (модель {args.model}, без контекста) ===\n")
        print(chat(args.model, args.question))
        return

    hits = search(args.question, args.chunk_size, args.k, args.mode)
    print(
        f"=== С RAG (модель {args.model}, chunks_{args.chunk_size}, {args.mode}) ===\n"
    )
    print(chat(args.model, build_prompt(args.question, hits)))
    print("\n--- найденные чанки ---")
    for h in hits:
        print(f"  doc_id={h.payload['doc_id']}  chunk_id={h.id}  score={h.score:.3f}")


if __name__ == "__main__":
    main()
