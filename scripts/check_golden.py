"""Vérifie le jeu de référence contre les PDF et calcule les pages pertinentes.

Pour chaque question, `answer_snippet` (extrait exact) doit apparaître dans le texte d'un PDF.
`--fix` écrit `expected_pages` (toutes les pages qui contiennent l'extrait) et
`reference_contexts` (passage autour de l'extrait). Le champ `validated` reste à `false` :
c'est un humain qui le passe à `true` après relecture.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.parsing import parse_pdf  # noqa: E402
from rag.retrieval import normalize_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_text(text)).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(ROOT / "data" / "benchmark_golden.json"))
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--fix", action="store_true")
    args = parser.parse_args()

    golden_path = Path(args.golden)
    items = json.loads(golden_path.read_text("utf-8"))
    pages_by_doc: dict[str, list] = {}
    failures = 0
    for item in items:
        doc = item["expected_doc"]
        if doc not in pages_by_doc:
            pdf = next(Path(args.raw_dir).rglob(f"{doc}.pdf"))
            pages_by_doc[doc] = parse_pdf(pdf, enable_ocr=False)
        snippet = squash(item["answer_snippet"])
        found = [p for p in pages_by_doc[doc] if snippet in squash(p.text)]
        status = "OK " if found else "ÉCHEC"
        failures += 0 if found else 1
        print(f"{status} {item['id']} {doc} pages={[p.page for p in found]} | {item['question']}")
        if args.fix and found:
            item["expected_pages"] = [p.page for p in found]
            first = squash(found[0].text)
            at = first.find(snippet)
            item["reference_contexts"] = [first[max(0, at - 300): at + len(snippet) + 300]]
    if args.fix:
        golden_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), "utf-8")
        print(f"Fichier mis à jour : {golden_path}")
    validated = sum(1 for i in items if i.get("validated"))
    print(f"{len(items)} triplets, {validated} validés humainement, {failures} échec(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
