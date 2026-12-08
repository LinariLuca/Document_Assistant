"""Web interface: streamlit run app.py"""

from pathlib import Path

import streamlit as st

from docassist.answer import NOT_FOUND, cite, extractive_answer, llm_answer
from docassist.ingest import load_folder
from docassist.retrieve import BM25

SAMPLE = Path(__file__).parent / "data" / "sample_docs"

st.set_page_config(page_title="Document Assistant", page_icon="📄")
st.title("📄 Document Assistant")
st.caption("Fai una domanda sui documenti: la risposta cita sempre da dove arriva.")


@st.cache_resource
def build_index(folder: str):
    """Reading and indexing is done once per folder, not at every question."""
    return BM25(load_folder(folder))


with st.sidebar:
    folder = st.text_input("Cartella dei documenti (.md, .txt, .pdf)", str(SAMPLE))
    use_llm = st.checkbox("Usa un modello locale (Ollama)")
    model = st.text_input("Nome del modello", "llama3.2", disabled=not use_llm)
    st.caption("Senza modello l'app riporta le frasi più pertinenti dei documenti.")

try:
    index = build_index(folder)
except (FileNotFoundError, NotADirectoryError) as problem:
    st.error(f"Non riesco a leggere i documenti: {problem}")
    st.stop()

question = st.text_input("La tua domanda", placeholder="Per esempio: quanti giorni di ferie ho?")
if question:
    hits = index.search(question, k=3)
    try:
        answer = llm_answer(question, hits, model) if use_llm else extractive_answer(question, hits)
    except OSError:  # Ollama not running
        st.error("Non riesco a contattare Ollama. Avvialo oppure togli la spunta al modello locale.")
        st.stop()
    (st.info if answer == NOT_FOUND else st.success)(answer)
    with st.expander("Fonti trovate"):
        for chunk, score in hits:
            st.markdown(f"**{cite(chunk)}** · punteggio {score:.1f}")
            st.write(chunk.text)
