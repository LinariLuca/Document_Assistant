import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from docassist.answer import NOT_FOUND, extractive_answer, llm_answer
from docassist.evaluate import evaluate, load_questions
from docassist.ingest import Chunk, load_folder, split_text
from docassist.retrieve import BM25, tokenize

DATA = Path(__file__).resolve().parent.parent / "data"
CHUNKS = load_folder(DATA / "sample_docs")


class IngestTest(unittest.TestCase):
    def test_all_files_are_read_and_pdf_chunks_know_their_page(self):
        self.assertEqual({c.source for c in CHUNKS}, {"ferie_e_permessi.md", "trasferte_e_rimborsi.md", "sicurezza_informatica.md",
                                                       "smart_working.md", "benvenuto_nuovi_assunti.md", "codice_etico.pdf"})
        self.assertEqual({c.page for c in CHUNKS if c.source == "codice_etico.pdf"}, {1, 2})
        self.assertTrue(all(c.page is None for c in CHUNKS if c.source.endswith(".md")))

    def test_markdown_chunks_start_with_their_title_and_heading(self):
        ferie = next(c for c in CHUNKS if "26 giorni" in c.text)
        self.assertTrue(ferie.text.startswith("Ferie e permessi - Ferie."))

    def test_long_text_is_split_at_sentence_ends(self):
        text = " ".join(f"Frase numero {i} con alcune parole." for i in range(60))
        pieces = split_text(text, max_words=40)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(p.split()) <= 40 and p.endswith(".") for p in pieces))

    def test_empty_folder_is_reported(self):
        with tempfile.TemporaryDirectory() as empty, self.assertRaises(FileNotFoundError):
            load_folder(empty)


class RetrieveTest(unittest.TestCase):
    def test_stemming_matches_singular_and_plural(self):
        self.assertEqual(tokenize("trasferta")[0], tokenize("trasferte")[0])
        self.assertNotEqual(tokenize("trasferta", stem=False), tokenize("trasferte", stem=False))

    def test_the_right_document_comes_first(self):
        top = BM25(CHUNKS).search("quanti giorni di ferie ho?", k=1)[0][0]
        self.assertEqual(top.source, "ferie_e_permessi.md")

    def test_unrelated_question_finds_nothing(self):
        self.assertEqual(BM25(CHUNKS).search("zzz qqq xxx"), [])

    def test_scores_are_sorted(self):
        scores = [s for _, s in BM25(CHUNKS).search("rimborso hotel", k=5)]
        self.assertEqual(scores, sorted(scores, reverse=True))


class AnswerTest(unittest.TestCase):
    def test_extractive_answer_quotes_the_document_and_cites_it(self):
        question = "Quanto rimborsano per l'hotel?"
        answer = extractive_answer(question, BM25(CHUNKS).search(question))
        self.assertIn("120 euro a notte", answer)
        self.assertTrue(answer.endswith("[trasferte_e_rimborsi.md]"))

    def test_sentences_unrelated_to_the_question_are_not_quoted(self):
        question = "Posso accettare un regalo da un fornitore?"
        answer = extractive_answer(question, BM25(CHUNKS).search(question))
        self.assertIn("50 euro", answer)
        self.assertNotIn("documento fittizio", answer)

    def test_pdf_citation_has_the_page(self):
        question = "Come segnalo una violazione in modo anonimo?"
        self.assertIn("codice_etico.pdf, pag. 2", extractive_answer(question, BM25(CHUNKS).search(question)))

    def test_no_hits_means_not_found(self):
        self.assertEqual(extractive_answer("boh", []), NOT_FOUND)
        self.assertEqual(llm_answer("boh", []), NOT_FOUND)

    def test_llm_answer_sends_only_the_retrieved_text_to_the_local_model(self):
        sent = {}

        def fake_urlopen(request, timeout):
            sent.update(json.loads(request.data))
            response = mock.MagicMock()
            response.__enter__.return_value.read.return_value = json.dumps({"response": " 26 giorni [ferie_e_permessi.md] "}).encode()
            return response

        hits = BM25(CHUNKS).search("ferie", k=2)
        with mock.patch("docassist.answer.urllib.request.urlopen", fake_urlopen):
            answer = llm_answer("Quante ferie?", hits, model="test-model")
        self.assertEqual(answer, "26 giorni [ferie_e_permessi.md]")
        self.assertEqual((sent["model"], sent["stream"]), ("test-model", False))
        self.assertIn("DOMANDA: Quante ferie?", sent["prompt"])
        self.assertIn("ferie_e_permessi.md", sent["prompt"])


class EvaluateTest(unittest.TestCase):
    def test_metrics_on_a_tiny_example(self):
        chunks = [Chunk("a", None, "gatti pelosi"), Chunk("b", None, "cani fedeli")]
        questions = [{"question": "gatti", "must_contain": "pelosi"}, {"question": "mele", "must_contain": "fedeli"}]
        result = evaluate(chunks, questions, k=1)
        self.assertEqual((result["hit@1"], result["mrr"]), (0.5, 0.5))
        self.assertEqual(len(result["failures"]), 1)

    def test_search_quality_on_the_sample_documents_does_not_get_worse(self):
        questions = load_questions(DATA / "eval_questions.json")
        with_stem = evaluate(CHUNKS, questions, stem=True)
        self.assertGreaterEqual(with_stem["hit@3"], 0.8)
        self.assertGreaterEqual(with_stem["hit@3"], evaluate(CHUNKS, questions, stem=False)["hit@3"])

    def test_every_evaluation_answer_exists_in_the_documents(self):
        text = " ".join(c.text.lower() for c in CHUNKS)
        for item in load_questions(DATA / "eval_questions.json"):
            self.assertIn(item["must_contain"].lower(), text, item)


def field(app, label):
    return next(t for t in app.text_input if t.label.startswith(label))


class AppTest(unittest.TestCase):
    def test_app_answers_a_question_and_shows_sources(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(DATA.parent / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        field(app, "La tua domanda").set_value("Quanti giorni di ferie ho?").run()
        self.assertFalse(app.exception)
        self.assertIn("26 giorni", app.success[0].value)

    def test_app_reports_a_wrong_folder(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(DATA.parent / "app.py"), default_timeout=30).run()
        field(app, "Cartella").set_value("/non/esiste").run()
        self.assertTrue(app.error)


if __name__ == "__main__":
    unittest.main()
