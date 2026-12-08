"""Read .md / .txt / .pdf files and cut them into small chunks that remember where they come from."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader

MAX_WORDS = 120  # a chunk is a few sentences: small enough to be precise, big enough to keep the context


@dataclass(frozen=True)
class Chunk:
    source: str           # file name, shown to the user as the citation
    page: Optional[int]   # page number for PDFs, None for text files
    text: str             # includes the section title, which helps the search


def split_text(text: str, max_words: int = MAX_WORDS) -> List[str]:
    """Split on blank lines; blocks that are still too long are cut at sentence ends."""
    pieces: List[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(block.split())
        if not block:
            continue
        current: List[str] = []
        for sentence in re.split(r"(?<=[.!?])\s+", block):
            if current and len(" ".join(current + [sentence]).split()) > max_words:
                pieces.append(" ".join(current))
                current = []
            current.append(sentence)
        pieces.append(" ".join(current))
    return pieces


def _chunks_from_markdown(name: str, text: str) -> List[Chunk]:
    """Every chunk starts with the title and the section heading it belongs to."""
    chunks, title, heading, body = [], "", "", []

    def flush():
        for piece in split_text("\n".join(body)):
            chunks.append(Chunk(name, None, " - ".join(filter(None, [title, heading])) + ". " + piece))
        body.clear()

    for line in text.splitlines():
        match = re.match(r"(#+)\s+(.*)", line)
        if match:
            flush()
            if len(match.group(1)) == 1:
                title, heading = match.group(2), ""
            else:
                heading = match.group(2)
        else:
            body.append(line)
    flush()
    return chunks


def load_file(path: Path) -> List[Chunk]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = PdfReader(str(path)).pages
        return [Chunk(path.name, number, piece)
                for number, page in enumerate(pages, start=1)
                for piece in split_text(page.extract_text() or "")]
    text = path.read_text(encoding="utf-8")
    if suffix == ".md":
        return _chunks_from_markdown(path.name, text)
    return [Chunk(path.name, None, piece) for piece in split_text(text)]


def load_folder(folder) -> List[Chunk]:
    """All supported files of a folder (not its subfolders), in alphabetical order."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".md", ".txt", ".pdf"})
    if not files:
        raise FileNotFoundError(f"No .md, .txt or .pdf files in {folder}")
    return [chunk for path in files for chunk in load_file(path)]
