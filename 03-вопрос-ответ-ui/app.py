"""
Веб-интерфейс на Streamlit.

В интерфейсе можно выбрать размер чанка, режим поиска, модель и количество
чанков, задать вопрос и получить ответ. Если галочка RAG включена, под ответом
показываются найденные чанки и название документа, из которого они взяты.
Если галочку выключить, модель отвечает без найденных чанков, и так удобно
сравнивать ответы с RAG и без RAG.

Запуск:

docker compose exec py streamlit run /app/03-вопрос-ответ-ui/app.py --server.address 0.0.0.0 --server.port 8501
Открыть http://localhost:8501
"""
import streamlit as st

from ask import build_prompt, chat
from retrieve import MODES, search

DOC_TITLES = {                     
    1: "Отпуска (гл. 19 ТК РФ)",
    2: "Командировки (гл. 24 ТК РФ)",
    3: "Дистанционная работа (гл. 49.1 ТК РФ)",
    4: "Персональные данные (гл. 14 ТК РФ)",
    5: "Приём на работу и испытание (гл. 11 ТК РФ)",
}

st.title("RAG: вопросы по трудовому законодательству")

chunk_size = st.selectbox("Коллекция (размер чанка)", [200, 500, 1000], index=1)
mode = st.selectbox("Режим поиска", MODES, index=2)
model = st.selectbox("LLM", ["qwen2.5:1.5b", "qwen2.5:0.5b", "qwen2.5:3b"], index=0)
k = st.slider("top-k", 1, 10, 3)
use_rag = st.checkbox("Использовать RAG (подставлять контекст)", value=True)
question = st.text_input("Вопрос", placeholder="Какой максимальный срок испытания при приеме на работу?")

if st.button("Спросить") and question:
    if use_rag:
        hits = search(question, chunk_size, k, mode)
        with st.spinner("Генерация..."):
            answer = chat(model, build_prompt(question, hits))
        st.markdown("### Ответ (с RAG)")
        st.write(answer)
        st.markdown("### Найденные чанки")
        for h in hits:
            p = h.payload
            st.markdown(f"**doc_id={p['doc_id']}** · {DOC_TITLES.get(p['doc_id'], '')} · "
                        f"score={h.score:.3f}")
            st.text(p["chunk_text"][:300])
    else:
        with st.spinner("Генерация..."):
            answer = chat(model, question)
        st.markdown("### Ответ (без RAG)")
        st.write(answer)
