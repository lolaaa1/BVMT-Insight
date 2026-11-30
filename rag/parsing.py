"""Lecture des documents sources : PDF (texte + tableaux) et fichiers texte."""
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

TEXT_SUFFIXES = {".txt", ".md"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]+")
_CID_RE = re.compile(r"\(cid:\d+\)", re.IGNORECASE)
_ARABIC_DIACRITICS = {
    chr(codepoint)
    for codepoint in (
        *range(0x0610, 0x061B),
        *range(0x064B, 0x0660),
        0x0670,
        *range(0x06D6, 0x06EE),
    )
}
_ARABIC_RUN_RE = re.compile(r"[\u0600-\u06ff]+(?:\s+[\u0600-\u06ff]+)*")
_ALEF_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_ARABIC_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
_ARABIC_ANCHORS = {
    "السادة", "العمداء", "الاجلاء", "الافاضل", "زميلاتي", "الفضليات", "زملائي",
    "الشركة", "التونسية", "للبنك", "حققت", "ارباحا", "صافية", "خلال", "السنة",
    "المالية", "المؤسسات", "العربية", "الاستثمارية", "نسبة", "الدين", "الحقوق",
    "الخاصة", "بلغت", "بالمائة", "الشركات", "المدرجة", "ارتفعت", "الاصول",
    "المادية", "غير",
}
_REVERSED_WORD_FIXES = {
    "االجالء": "الاجلاء",
    "االصول": "الاصول",
    "االفاضل": "الافاضل",
    "زميالتي": "زميلاتي",
    "وزمالئي": "وزملائي",
}
logger = logging.getLogger(__name__)
_OCR_WARNED = False


@dataclass
class PageContent:
    page: int
    text: str
    tables: list[str] = field(default_factory=list)  # tableaux en Markdown
    lang: str = "unknown"
    extraction_mode: str = "native"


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


def normalize_arabic_text(text: str) -> str:
    """Normalise les formes Unicode, diacritiques, alefs et chiffres arabes."""
    normalized = unicodedata.normalize("NFKC", text).translate(_ALEF_VARIANTS)
    normalized = normalized.translate(_ARABIC_DIGITS)
    return "".join(
        char for char in normalized
        if char != "\u0640" and char not in _ARABIC_DIACRITICS
    )


def is_arabic_reversed(text: str) -> bool:
    """Détecte une inversion probable à partir de mots arabes reconnaissables."""
    words = _ARABIC_RE.findall(normalize_arabic_text(text))
    words = [word for word in words if len(word) >= 3]
    if len(words) < 2:
        return False
    normal_score = sum(word in _ARABIC_ANCHORS for word in words)
    reversed_score = sum(word[::-1] in _ARABIC_ANCHORS for word in words)
    return reversed_score >= 2 and reversed_score > normal_score


def fix_reversed_arabic(text: str) -> str:
    """Inverse les seuls mots arabes si la page présente les indices d'un RTL inversé."""
    if not is_arabic_reversed(text):
        return text

    def reverse_run(match: re.Match[str]) -> str:
        words = []
        for word in reversed(match.group().split()):
            normalized = normalize_arabic_text(word[::-1])
            ending = ""
            while normalized and unicodedata.category(normalized[-1]).startswith("P"):
                ending = normalized[-1] + ending
                normalized = normalized[:-1]
            corrected = _REVERSED_WORD_FIXES.get(normalized, normalized)
            words.append(corrected + ending)
        return " ".join(words)

    return _ARABIC_RUN_RE.sub(reverse_run, text)


def clean_text(text: str) -> str:
    text = normalize_arabic_text(text)
    text = fix_reversed_arabic(text)
    return re.sub(r"\s+", " ", text).strip()


def detect_language(text: str) -> str:
    has_arabic = bool(re.search(r"[\u0600-\u06ff]", text))
    has_latin = bool(re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", text))
    if has_arabic and has_latin:
        return "mixed"
    if has_arabic:
        return "ar"
    if has_latin:
        return "fr"
    return "unknown"


def needs_ocr(text: str, tables: list[str]) -> bool:
    if tables:
        return False
    text_without_cids = _CID_RE.sub("", text)
    return sum(char.isalpha() for char in text_without_cids) < 15


def _warn_ocr_unavailable(reason: str) -> None:
    global _OCR_WARNED
    if not _OCR_WARNED:
        logger.warning("Repli OCR indisponible : %s", reason)
        _OCR_WARNED = True


def ocr_pdf_page(path: Path, page_index: int, lang: str = "fra+ara") -> str:
    """Extrait une page scannée via PDFium et Tesseract, sans les charger au démarrage."""
    try:
        import pypdfium2 as pdfium
        import pytesseract
    except ImportError as exc:
        _warn_ocr_unavailable(
            "installez pypdfium2 et pytesseract, ainsi que le binaire Tesseract"
        )
        logger.debug("Dépendance OCR absente : %s", exc)
        return ""

    document = pdfium.PdfDocument(str(path))
    try:
        image = document[page_index].render(scale=3).to_pil()
        return pytesseract.image_to_string(image, lang=lang)
    except pytesseract.TesseractNotFoundError:
        _warn_ocr_unavailable(
            "binaire Tesseract introuvable ; installez Tesseract avec les langues fra et ara"
        )
        return ""
    except pytesseract.TesseractError as exc:
        _warn_ocr_unavailable(f"échec de Tesseract (langues fra/ara installées ?) : {exc}")
        return ""
    finally:
        document.close()


def parse_pdf(path: Path, enable_ocr: bool = True) -> list[PageContent]:
    import pdfplumber  # import tardif : inutile pour les tests unitaires

    pages: list[PageContent] = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables = [t for t in (table_to_markdown(r) for r in page.extract_tables()) if t]
            extraction_mode = "native"
            if enable_ocr and needs_ocr(text, tables):
                ocr_text = ocr_pdf_page(path, number - 1)
                if ocr_text.strip():
                    text = ocr_text
                    extraction_mode = "ocr"
            text = clean_text(text)
            pages.append(
                PageContent(
                    page=number,
                    text=text,
                    tables=tables,
                    lang=detect_language(text),
                    extraction_mode=extraction_mode,
                )
            )
    return pages


def parse_text(path: Path) -> list[PageContent]:
    text = clean_text(path.read_text(encoding="utf-8"))
    return [PageContent(page=1, text=text, lang=detect_language(text))]


def load_document(path: Path) -> list[PageContent]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix in TEXT_SUFFIXES:
        return parse_text(path)
    raise ValueError(f"Extension non supportée : {path.suffix}")
