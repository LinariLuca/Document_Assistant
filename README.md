# 📄 Document Assistant

Ask questions **in Italian** about a folder of company documents (`.pdf`, `.md`, `.txt`) and get an answer that **always says where it comes from** (file and page).

It is a *retrieval-augmented* assistant (RAG) built step by step, with a part that most demos skip: **a way to measure whether it works**.

---

## 🚀 What it does

✅ Reads PDF, Markdown and text files and cuts them into small chunks that remember their file, section and page
✅ Finds the chunks most related to a question with **BM25** (the ranking formula behind classic search engines), with a light Italian stemming
✅ Answers in two ways:
  - **No model needed:** it quotes the most relevant sentences of the best chunk
  - **Local language model:** a model running on your computer with [Ollama](https://ollama.com) writes the answer, only from the retrieved text
✅ Says *"Non ho trovato la risposta nei documenti"* when nothing matches, instead of inventing
✅ Web interface (Streamlit) and command line
✅ **Evaluation:** 30 questions with a known right answer measure hit@1, hit@3 and MRR

The sample documents belong to a fictional company (*Rossi Meccanica S.r.l.*): leave, expenses, IT security, remote work, onboarding and a code of conduct (a 2-page PDF).

---

## 📊 How good is the search?

`python -m docassist eval` on the 30 sample questions (written with different words from the documents on purpose):

| Search | hit@1 | hit@3 | MRR |
|---|---|---|---|
| BM25, exact words | 0.67 | 0.77 | 0.73 |
| BM25 + stemming (default) | 0.70 | 0.83 | 0.78 |

*hit@k* = the right passage is among the first k results. *MRR* = average of 1/position of the right passage.

The failures are the interesting part: BM25 only matches **words**, so it fails when the question and the document say the same thing differently (*"se mi ammalo"* vs *"malattia"*, *"in sede"* vs *"in ufficio"*). That is the limit the next step addresses (see the roadmap). With only 30 questions, small differences between variants are within the noise.

---

## 📂 Project Structure

- **docassist/ingest.py** – Reads files and builds the chunks
- **docassist/retrieve.py** – BM25 search
- **docassist/answer.py** – Extractive answer or local-model answer
- **docassist/evaluate.py** – hit@k and MRR
- **docassist/\_\_main\_\_.py** – Command line (`ask`, `eval`)
- **app.py** – Streamlit interface
- **data/sample_docs/** – Fictional company documents
- **data/eval_questions.json** – The 30 evaluation questions
- **tests/** – Automated tests (including the web app)

---

## ⚙️ Requirements

- Python 3.9+
- `pip install -r requirements.txt` (`pypdf` and `streamlit`)
- Optional: [Ollama](https://ollama.com) with a model, e.g. `ollama pull llama3.2`

---

## 💡 How to Run

```bash
git clone <this repository>
cd Document_Assistant
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py                                   # web interface
python -m docassist ask "Quanti giorni di ferie ho?"   # command line
python -m docassist ask "Quanti giorni di ferie ho?" --model llama3.2   # with a local model
python -m docassist eval                               # measure the search quality
python -m unittest discover -s tests -v                # tests
```

To use your own documents, put them in a folder and type its path in the sidebar (or use `--docs folder`).

> The local-model mode is tested with a simulated server only; try it with Ollama running.

---

## ⚠️ Limits

- The search compares words, not meaning (see above).
- Scanned PDFs (images) have no text to read: they would need OCR.
- The sample documents are small and written by me: the numbers show the method, not the performance on real company data.

---

## 📌 Roadmap

1. **Semantic search** with multilingual embeddings, compared with BM25 on the same questions, plus a hybrid of the two
2. A better check of the *answers* (not only of the search): does the answer say only what the sources say?
3. Upload files from the web interface

---

## 📬 Contact & Collaboration

For questions, suggestions, or collaborations on this or **other larger projects**, feel free to reach out:

📧 **luca.linari@gmail.com**
