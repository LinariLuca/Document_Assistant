"""Command line: python -m docassist ask "domanda"   |   python -m docassist eval"""

import argparse
from pathlib import Path

from .answer import extractive_answer, llm_answer
from .evaluate import evaluate, load_questions
from .ingest import load_folder
from .retrieve import BM25

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    parser = argparse.ArgumentParser(prog="docassist")
    parser.add_argument("command", choices=["ask", "eval"])
    parser.add_argument("question", nargs="?", help="the question (for ask)")
    parser.add_argument("--docs", default=str(DATA / "sample_docs"), help="folder with .md/.txt/.pdf files")
    parser.add_argument("--model", help="use this local Ollama model instead of quoting the documents")
    args = parser.parse_args()
    chunks = load_folder(args.docs)

    if args.command == "eval":
        questions = load_questions(DATA / "eval_questions.json")
        for stem in (False, True):
            result = evaluate(chunks, questions, stem=stem)
            print(f"stemming={'on ' if stem else 'off'}  hit@1={result['hit@1']:.2f}  hit@3={result['hit@3']:.2f}  MRR={result['mrr']:.2f}")
            for failure in result["failures"]:
                print("   not in the first 3:", failure["question"])
        return

    if not args.question:
        parser.error("ask needs a question")
    hits = BM25(chunks).search(args.question, k=3)
    print(llm_answer(args.question, hits, args.model) if args.model else extractive_answer(args.question, hits))


if __name__ == "__main__":
    main()
