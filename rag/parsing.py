"""Lecture des documents sources : PDF (texte + tableaux) et fichiers texte."""
from dataclasses import dataclass, field
from pathlib import Path

TEXT_SUFFIXES = {".txt", ".md"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}


@dataclass
class PageContent:
    page: int
    text: str
    tables: list[str] = field(default_factory=list)  # tableaux en Markdown


def table_to_markdown(rows: list[list[str | None]]) -> str:
    """Convertit un tableau pdfplumber en Markdown (cellules vides -> chaîne vide)."""
    clean = [[(c or "").replace("\n", " ").strip() for c in row] for row in rows if row]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]
    lines = ["| " + " | ".join(clean[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in clean[1:]]
    return "\n".join(lines)


def parse_pdf(path: Path) -> list[PageContent]:
    import pdfplumber  # import tardif : inutile pour les tests unitaires

    pages: list[PageContent] = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables = [t for t in (table_to_markdown(r) for r in page.extract_tables()) if t]
            pages.append(PageContent(page=number, text=text, tables=tables))
    return pages


def parse_text(path: Path) -> list[PageContent]:
    return [PageContent(page=1, text=path.read_text(encoding="utf-8"))]


def load_document(path: Path) -> list[PageContent]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix in TEXT_SUFFIXES:
        return parse_text(path)
    raise ValueError(f"Extension non supportée : {path.suffix}")
