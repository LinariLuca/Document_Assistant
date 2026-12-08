"""Turn the retrieved chunks into an answer with its sources. Two modes: no model at all, or a local model via Ollama."""

from __future__ import annotations

import json
import re
import urllib.request
from typing import List, Tuple

from .ingest import Chunk
from .retrieve import tokenize

NOT_FOUND = "Non ho trovato la risposta nei documenti."
OLLAMA_URL = "http://localhost:11434/api/generate"


def cite(chunk: Chunk) -> str:
    return f"{chunk.source}, pag. {chunk.page}" if chunk.page else chunk.source


def extractive_answer(question: str, hits: List[Tuple[Chunk, float]], sentences: int = 2) -> str:
    """No language model: quote the sentences of the best chunk that share the most words with the question."""
    if not hits:
        return NOT_FOUND
    best = hits[0][0]
    wanted = set(tokenize(question))
    parts = re.split(r"(?<=[.!?])\s+", best.text.split(". ", 1)[-1])  # drop the "Title - Heading." prefix
    overlap = [len(wanted & set(tokenize(part))) for part in parts]
    ranked = sorted(range(len(parts)), key=lambda i: -overlap[i])[:sentences]
    ranked = [i for i in ranked if overlap[i] > 0] or ranked[:1]  # never quote a sentence that shares no word with the question
    return " ".join(parts[i] for i in sorted(ranked)) + f"  [{cite(best)}]"


def llm_answer(question: str, hits: List[Tuple[Chunk, float]], model: str = "llama3.2", url: str = OLLAMA_URL) -> str:
    """A local model (Ollama) writes the answer, but only from the retrieved text."""
    if not hits:
        return NOT_FOUND
    context = "\n\n".join(f"[{cite(c)}] {c.text}" for c, _ in hits)
    prompt = ("Rispondi in italiano alla domanda usando SOLO i documenti qui sotto. "
              f"Se la risposta non c'è, scrivi: {NOT_FOUND} Cita la fonte tra parentesi quadre.\n\n"
              f"DOCUMENTI:\n{context}\n\nDOMANDA: {question}\nRISPOSTA:")
    request = urllib.request.Request(url, json.dumps({"model": model, "prompt": prompt, "stream": False}).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())["response"].strip()
