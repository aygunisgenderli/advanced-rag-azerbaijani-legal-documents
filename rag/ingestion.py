"""Extract only the verified 2025–2028 strategy body (sections 1–7)."""
from dataclasses import dataclass
from pathlib import Path
import re
import urllib.request
import hashlib
import unicodedata

PDF_URL = "https://static.president.az/upload/Files/2025/03/19/5a0fb1886a7316cb1b95458f366c1bd6_3415396.pdf"
OFFICIAL_URL = "https://president.az/az/articles/view/68365"
# Verified against the official March 19, 2025 PDF; physical PDF page numbers.
HEADINGS = (
    (1, 3, "Qısa xülasə"),
    (2, 5, "Qlobal trendlər"),
    (3, 6, "Mövcud vəziyyətin təhlili"),
    (4, 9, "Hədəf göstəriciləri"),
    (5, 10, "Strategiyanın məqsədləri"),
    (6, 11, "Strategiyanın prioritet istiqamətləri"),
    (7, 15, "Maliyyələşdirmə mexanizmləri"),
    (8, 16, "Strategiyanın həyata keçirilməsi üzrə Tədbirlər Planı"),
)


@dataclass(frozen=True)
class Section:
    number: int
    title: str
    text: str
    # Each tuple gives a physical PDF page and the offsets in this section.
    page_spans: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class Chunk:
    id: str
    section: int
    title: str
    pages: tuple[int, ...]
    text: str
    start: int
    end: int

    @property
    def url(self):
        return f"{PDF_URL}#page={self.pages[0]}"


def download_pdf(path="data/az_ai_strategy.pdf"):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(PDF_URL, headers={"User-Agent": "AI-Strategy-RAG/1.0"})
    with urllib.request.urlopen(req, timeout=45) as response:
        content = response.read(10_000_001)
    if not content.startswith(b"%PDF-") or len(content) > 10_000_000:
        raise ValueError("Unexpected PDF response; download the official PDF manually.")
    temp = path.with_suffix(".part")
    temp.write_bytes(content)
    temp.replace(path)
    return path


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).replace("\u00ad", "").split())


def read_strategy(path):
    """Return cover, contents, seven sections and source fingerprint.

    The cover and TOC are retained as front matter but are not indexed:
    TOC entries would otherwise leak mentions of sections 8–9 into retrieval.
    """
    import fitz

    path = Path(path)
    with fitz.open(path) as pdf:
        if len(pdf) != 24:
            raise ValueError("Unexpected edition: expected the official 24-page PDF.")
        pages = {}
        for p in range(1, 17):
            raw = pdf[p - 1].get_text()
            # Only remove the standalone page number at the start.
            raw = re.sub(rf"^\s*{p}\s*\n", "", raw, count=1)
            pages[p] = normalize(raw)
            if not pages[p]:
                raise ValueError(f"Cannot extract text from page {p}.")
    if "2025–2028" not in pages[1] or "Mündəricat" not in pages[2]:
        raise ValueError("Unexpected strategy cover or table of contents.")

    boundaries = []
    for number, page, title in HEADINGS:
        # Exact title on the verified physical page; no percentage fallback.
        pattern = rf"(?<!\S){number}\.\s+{re.escape(title)}(?=\s|$)"
        matches = list(re.finditer(pattern, pages[page]))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one section {number} heading on page {page}.")
        boundaries.append((page, matches[0].start()))
    if boundaries != sorted(boundaries):
        raise ValueError("Section headings are out of order.")

    sections = []
    for i, (number, _, title) in enumerate(HEADINGS[:-1]):
        first, start = boundaries[i]
        last, stop = boundaries[i + 1]
        parts, spans, cursor = [], [], 0
        for page in range(first, last + 1):
            segment = pages[page][start if page == first else 0:stop if page == last else None].strip()
            if not segment:
                continue
            if parts:
                cursor += 1  # separator between consecutive physical pages
            parts.append(segment)
            spans.append((page, cursor, cursor + len(segment)))
            cursor += len(segment)
        text = " ".join(parts)
        if len(text) <= len(title) + 3:
            raise ValueError(f"Section {number} is empty.")
        sections.append(Section(number, title, text, tuple(spans)))
    # Section 8 starts on page 16; nothing from that page should be indexed.
    if any(p > 15 for section in sections for p, _, _ in section.page_spans):
        raise ValueError("Content outside permitted page range.")
    return {"cover": pages[1], "contents": pages[2], "sections": sections,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def create_chunks(sections, chunk_size=500, overlap=50):
    if not isinstance(chunk_size, int) or not isinstance(overlap, int) or not 0 <= overlap < chunk_size:
        raise ValueError("Require integer 0 <= overlap < chunk_size.")
    chunks = []
    for section in sections:
        start = 0
        while start < len(section.text):
            end = min(start + chunk_size, len(section.text))
            pages = tuple(p for p, a, b in section.page_spans if a < end and b > start)
            chunks.append(Chunk(f"C{len(chunks)+1:03d}", section.number, section.title,
                                pages, section.text[start:end], start, end))
            if end == len(section.text):
                break
            start += chunk_size - overlap
    if not chunks:
        raise ValueError("No chunks to index.")
    return chunks
