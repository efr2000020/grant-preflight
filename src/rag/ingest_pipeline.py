"""Unified PDF ingestion, auto-repair and verification gate for the scholarship corpus.

    python -m src.rag.ingest_pipeline              # rebuild data/processed/clean_pages.jsonl (and fix the manifest)
    python -m src.rag.ingest_pipeline --check-only # audit only, change nothing
    python -m src.rag.ingest_pipeline --accept NEW.pdf  # record a reviewed new or updated PDF

Provenance: each manifest row records the sha256 of the file a person reviewed. A changed file or an untracked
PDF fails the gate and nothing is written, so a tampered or planted document cannot reach retrieval.

Paths are resolved from the repo root, so the command works from any working directory.
"""

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = "data/corpus_manifest.csv"
RAW_DIR = "data/raw_calls"
CLEAN_JSONL_PATH = "data/processed/clean_pages.jsonl"

MANIFEST_COLS = [
    "doc_id", "program_id", "country_region", "application_cycle", "cycle_status",
    "deadline_date", "doc_type", "title", "source_url", "publication_date",
    "date_source", "license", "is_2026", "filename",
    "access_date", "date_basis", "audience", "intake_level", "sha256",
]

# Table-of-contents lines end in dot leaders and a page number. They match every query in BM25
# and point to no real content, so they are stripped. A page left with almost nothing is skipped.
TOC_LINE = re.compile(r"\.{6,}\s*\d+\s*$")
TOC_MIN_KEEP_CHARS = 120


EXCLUDED_PAGES_PATH = "data/excluded_pages.json"


def load_excluded_pages(path: str | os.PathLike = EXCLUDED_PAGES_PATH,
                        known_docs: set[str] | None = None) -> dict[str, set[int]]:
    """Pages left out on purpose: {doc_id: {page numbers}}. Each entry must give a reason and name a known doc."""
    p = Path(path)
    if not p.exists():
        return {}
    out: dict[str, set[int]] = {}
    for entry in json.loads(p.read_text(encoding="utf-8"))["pages"]:
        if not str(entry.get("reason", "")).strip():
            raise ValueError(f"{p}: every excluded page needs a reason ({entry.get('doc_id')})")
        if known_docs is not None and entry["doc_id"] not in known_docs:
            raise ValueError(f"{p}: unknown doc_id {entry['doc_id']}")
        out.setdefault(entry["doc_id"], set()).update(int(n) for n in entry["pages"])
    return out


def strip_toc_lines(text: str) -> tuple[str, int]:
    """Remove table-of-contents lines (and a bare 'Contents' heading once three or more are found)."""
    lines = text.split("\n")
    toc = [i for i, line in enumerate(lines) if TOC_LINE.search(line)]
    if len(toc) < 3:
        return text, 0
    drop = set(toc)
    drop.update(i for i, line in enumerate(lines) if line.strip().lstrip("#").strip().lower() in SKIP_EXACT_HEADERS)
    kept = "\n".join(line for i, line in enumerate(lines) if i not in drop)
    return re.sub(r"\n{3,}", "\n\n", kept).strip(), len(toc)

KEEP_HYPHEN_PREFIXES = {
    "non", "one", "two", "three", "four", "five", "six", "full", "part",
    "co", "sub", "pre", "post", "mid", "short", "long", "self", "multi",
    "inter", "cross", "state", "well", "high", "low", "first", "second",
    "third", "re", "e", "dual", "double", "joint", "on", "off"
}

TRAILING_CONNECTORS = {
    "and", "or", "of", "to", "for", "in", "on", "at", "by", "with", "from", "the", "a", "an"
}

SKIP_EXACT_HEADERS = {"daad", "contents", "table of contents"}
BULLET_CHARS = {"•", "➢", "▪", "◦", "o", "-", "–"}

CHECKLIST_COLS = [
    (278, 310, "Online application form"),
    (311, 346, "Motivation Letter"),
    (347, 399, "Proof of language proficiency & translation"),
    (400, 441, "School certificates & translation"),
    (442, 482, "Transcript of Records & translations"),
    (483, 525, "National ID / valid passport copy"),
    (526, 560, "Copy of valid passport"),
    (561, 624, "Acceptance of Statement in online system"),
    (625, 650, "Research Plan"),
    (651, 683, "Letter of Recommendation"),
    (684, 715, "Statement of the Supervisor**"),
    (716, 745, "Portfolio"),
]

CHECKLIST_LEGEND = (
    "Legend: ✓ = Mandatory upload until 15 January | "
    "✓m = Mandatory upload until 15 March | "
    "? = Upload until 15 January if available (or later per missing-document rules) | "
    "— = Not required."
)


def infer_program_metadata(filename: str, doc: pymupdf.Document) -> dict:
    low = filename.lower()
    first_pg = (doc[0].get_text("text") if len(doc) else "").lower()
    meta_date = (doc.metadata or {}).get("/ModDate", "")
    year_match = re.search(r"(202[4-9])", meta_date) or re.search(r"(202[4-9])", low)
    pub_year = year_match.group(1) if year_match else "2026"
    pub_date = f"{pub_year}-01-01"

    if "stip" in low or "hungar" in low or "tempus" in first_pg:
        prog, region = "stipendium_hungaricum", "Hungary"
    elif "daad" in low or "daad" in first_pg:
        prog, region = "daad", "Germany"
    elif "eiffel" in low or "campus france" in first_pg:
        prog, region = "france_eiffel", "France"
    elif "fulbright" in low or "fulbright" in first_pg:
        prog, region = "fulbright_egypt", "USA"
    elif "chevening" in low or "chevening" in first_pg:
        prog = "chevening_fellowship" if "fellow" in low or "coptic" in low else "chevening_scholarship"
        region = "UK"
    elif "erasmus" in low or "mundus" in low:
        prog, region = "erasmus_mundus", "EU"
    else:
        prog, region = "other_scholarship", "International"

    doc_type = "checklist" if "checklist" in low else ("post_award_terms" if "terms" in low else "application_call")
    stem = os.path.splitext(os.path.basename(filename))[0]
    doc_id = re.sub(r"[^A-Za-z0-9]+", "_", stem).upper().strip("_")

    return {
        "doc_id": doc_id,
        "program_id": prog,
        "country_region": region,
        "application_cycle": f"{pub_year}-{int(pub_year)+1}" if pub_year.isdigit() else "2026-2027",
        "cycle_status": "CHECK_CALL",
        "deadline_date": "CHECK_CALL",
        "doc_type": doc_type,
        "title": stem.replace("_", " "),
        "source_url": "LOCAL_UPLOAD_PENDING_URL",
        "publication_date": pub_date,
        "date_source": "Auto-inferred (verify source_url & publication_date)",
        "license": "Public Scholarship Document (verify license)",
        "is_2026": "true" if pub_year == "2026" else "false",
        "filename": filename.replace("\\", "/"),
        "access_date": "",
        "date_basis": "auto_inferred",
        "audience": "unknown",
        "intake_level": "",
    }


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sync_manifest_with_disk(
    manifest_rows: list[dict], fix: bool, accept: Sequence[str] = ()
) -> tuple[list[dict], list[str]]:
    """Report PDFs on disk that the manifest does not list. Only files a person has reviewed and passed with
    --accept are added (a planted PDF must never reach the corpus on a routine --fix)."""
    notes = []
    by_file = {os.path.basename(r["filename"]): r for r in manifest_rows}
    disk_pdfs = sorted(f for f in os.listdir(RAW_DIR) if f.lower().endswith(".pdf") and not f.startswith("."))

    for fname in disk_pdfs:
        if fname not in by_file:
            full_path = os.path.join(RAW_DIR, fname)
            if fix and fname in accept:
                notes.extend(compress_bloated_pdf(full_path, fix=True))  # before hashing: compression rewrites
                doc = pymupdf.open(full_path)
                new_row = infer_program_metadata(full_path, doc)
                doc.close()
                manifest_rows.append(new_row)
                by_file[fname] = new_row
                notes.append(f"ADDED reviewed PDF to manifest: {fname} (doc_id={new_row['doc_id']})")
            else:
                notes.append(f"UNTRACKED PDF on disk: {fname} (review it, then run with --fix --accept {fname})")

    for r in manifest_rows:
        if not os.path.exists(r["filename"]):
            notes.append(f"MISSING FILE referenced in manifest: {r['doc_id']} -> {r['filename']}")

    return manifest_rows, notes


def compress_bloated_pdf(path: str, fix: bool) -> list[str]:
    notes = []
    size_kb = os.path.getsize(path) / 1024
    doc = pymupdf.open(path)
    n_pages = max(len(doc), 1)
    kb_per_page = size_kb / n_pages
    if kb_per_page > 140.0 and size_kb > 200.0:
        if fix:
            text_before = "\n".join(p.get_text("text") for p in doc)
            doc.rewrite_images(dpi_threshold=120, dpi_target=72, quality=60)
            tmp_path = path + ".tmp"
            doc.save(tmp_path, garbage=4, deflate=True)
            doc.close()
            check_doc = pymupdf.open(tmp_path)
            text_after = "\n".join(p.get_text("text") for p in check_doc)
            check_doc.close()
            if text_before == text_after:
                os.replace(tmp_path, path)
                after_kb = os.path.getsize(path) / 1024
                notes.append(f"COMPRESSED {os.path.basename(path)}: {size_kb:.1f} KB -> {after_kb:.1f} KB (0 text diff)")
            else:
                os.remove(tmp_path)
                notes.append(f"SKIPPED compression on {os.path.basename(path)}: text diff detected")
        else:
            doc.close()
            notes.append(f"BLOATED PDF ({size_kb:.1f} KB / {kb_per_page:.1f} KB/pg): {os.path.basename(path)}")
    else:
        doc.close()
    return notes


def repair_hyphens(text: str) -> str:
    def _repl(match: re.Match) -> str:
        left, right = match.group(1), match.group(2)
        if left.lower() in KEEP_HYPHEN_PREFIXES:
            return f"{left}-{right}"
        return f"{left}{right}"

    return re.sub(r"\b([A-Za-z]{2,})-\n([a-z]{2,})\b", _repl, text)


MARGIN_BAND = 0.08  # top and bottom 8% of the page height


def margin_key(line: str) -> str:
    """A line with every digit replaced, so a running footer matches on every page ("3 of 6", "4 of 6")."""
    return re.sub(r"\d", "#", re.sub(r"\s+", " ", line).strip())


def detect_repeated_margin_lines(doc: pymupdf.Document) -> set[str]:
    """margin_key of lines that repeat on at least 65% of pages (and at least 3): page headers and footers.

    Two kinds: (1) the same text anywhere on the page, without a year in it (titles, breadcrumbs), as before;
    (2) text in the top or bottom band of the page, compared with digits ignored, so footers that carry a date
    and a page counter ("Updated 2026-12-13 ... 3 of 6") are found too.
    """
    if len(doc) < 3:
        return set()
    line_counts = Counter()
    for page in doc:
        height = page.rect.height or 1.0
        seen_on_page = set()
        for line in page.get_text("text").splitlines():
            s = re.sub(r"\s+", " ", line).strip()
            if 3 <= len(s) <= 90 and not re.search(r"\d{4}", s):
                seen_on_page.add(margin_key(s))
        for block in page.get_text("dict")["blocks"]:
            for ln in block.get("lines", []):
                y0, y1 = ln["bbox"][1] / height, ln["bbox"][3] / height
                s = " ".join("".join(sp["text"] for sp in ln.get("spans", [])).split())
                if 3 <= len(s) <= 160 and (y1 <= MARGIN_BAND or y0 >= 1 - MARGIN_BAND):
                    seen_on_page.add(margin_key(s))
        for s in seen_on_page:
            line_counts[s] += 1
    threshold = max(3, int(len(doc) * 0.65))
    return {s for s, c in line_counts.items() if c >= threshold and s.lower() not in SKIP_EXACT_HEADERS}


# Typographic ligatures, and bullets drawn from symbol fonts (Wingdings/Symbol private-use code points).
LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
                           "\ufb05": "st", "\ufb06": "st",
                           "\uf09f": "•", "\uf0b7": "•", "\uf0a7": "•", "\uf076": "•", "\uf0d8": "•", "\uf0fc": "•",
                           "\uf081": "①", "\uf082": "②", "\uf083": "③", "\uf09e": "·"})  # checked against GKS-U p. 15
# Real long words in upper case; the glued-capitals check looks for words run together by extraction.
LONG_CAPS_WORDS = {"QUALIFICATIONS", "RECOMMENDATION", "MONBUKAGAKUSHO", "INCOMPATIBILITY"}


def clean_prose_text(text: str, repeated_lines: set[str] | None = None) -> str:
    text = text.replace("\xa0", " ").replace("\u202f", " ").translate(LIGATURES)
    # 1. Strip complete and page-split inline bracketed URLs BEFORE hyphen repair
    text = re.sub(r"\[\s*https?://[^\]]*\]", "", text, flags=re.DOTALL)
    text = re.sub(r"\[\s*https?://[^\]]*$", "", text, flags=re.DOTALL)
    text = re.sub(r"^\s*[A-Za-z0-9/_?=&%.#-]+\]", "", text)
    # 2. Strip browser print headers/footers, page counters, and UI buttons
    text = re.sub(r"^\s*\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}\s*(?:[AP]M)?.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*https?://\S+(?:\s+\d+/\d+)?\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*page\s+\d+\s*(?:/\s*\d+|\s+of\s+\d+)?\s*$", "", text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r"^\s*Ask your question\s*$", "", text, flags=re.MULTILINE | re.IGNORECASE)

    if repeated_lines:
        filtered = []
        for line in text.splitlines():
            norm = margin_key(line)
            if norm in repeated_lines and not norm.startswith("##"):
                continue
            filtered.append(line)
        text = "\n".join(filtered)

    text = repair_hyphens(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def render_span_text(span: dict) -> str:
    chars = span.get("chars", [])
    if not chars:
        return span.get("text", "").replace("\xa0", " ").replace("\u202f", " ")
    out = []
    prev_x1 = None
    gap_thresh = span.get("size", 10.0) * 0.16
    for ch in chars:
        c = " " if ch["c"] in ("\xa0", "\u202f") else ch["c"]
        x0, _, x1, _ = ch["bbox"]
        if prev_x1 is not None and (x0 - prev_x1) > gap_thresh and out and not out[-1].endswith(" ") and c != " ":
            out.append(" ")
        out.append(c)
        prev_x1 = x1
    return "".join(out)


def is_span_bold(span: dict) -> bool:
    return "bold" in span.get("font", "").lower() or bool(span.get("flags", 0) & 16)


def classify_heading(text: str, max_sz: float, all_alpha_bold: bool, body_size: float) -> bool:
    if len(text) < 3 or len(text) > 140 or not re.search(r"[A-Za-z]", text):
        return False
    if text.strip().lower() in SKIP_EXACT_HEADERS:
        return False
    if re.search(r"\.{3,}\s*\d+\s*$", text):
        return False
    if text.startswith(("http", "www.", "*", "(", "•", "➢", "▪", "-", "–")):
        return False
    if re.match(r"^\d{1,2}/\d{1,2}/\d{2,4}", text):
        return False
    if not (text[0].isupper() or text[0].isdigit()):
        return False
    if re.match(r"^(?:[a-z]\)|[ivx]+\)|o\s+)\S*", text):
        return False
    if re.match(r"^(?:page\s*)?\d+(?:\s*/\s*\d+)?$", text, re.IGNORECASE):
        return False
    if "=" in text or "@" in text or text.endswith((".", ",", ";")):
        return False

    words = text.split()
    if text.endswith(":") and not (
        all_alpha_bold and (max_sz >= body_size + 1.5 or text[:-1].isupper()) and len(words) <= 13
    ):
        return False

    if words[-1].lower().strip("():") in TRAILING_CONNECTORS:
        return False

    if max_sz >= body_size + 2.5 or (all_alpha_bold and max_sz >= body_size + 1.2):
        return len(words) <= 22

    is_numbered = bool(re.match(r"^(?:[IVX]+\.|[0-9]+(?:\.[0-9]+)*\.?)\s+[A-Z]", text))
    if is_numbered and all_alpha_bold:
        return len(words) <= 22

    return all_alpha_bold and max_sz >= body_size - 0.2 and len(words) <= 13


def point_in_rects(xc: float, yc: float, rects: list[tuple[float, float, float, float]]) -> bool:
    return any(x0 - 2 <= xc <= x1 + 2 and y0 - 2 <= yc <= y1 + 2 for x0, y0, x1, y1 in rects)


def extract_checklist_pages(doc: pymupdf.Document) -> list[tuple[int, list[str], str]]:
    anchors = []
    for pno in range(min(3, len(doc))):
        for w in doc[pno].get_text("words"):
            if (pno > 0 or w[1] >= 270) and 285 <= w[0] <= 302 and w[4] == "✓":
                anchors.append((pno, w[1]))
    anchors.sort()

    page_rows = {1: [], 2: [], 3: []}
    mode, level = "", ""

    for idx, (pno, y_row) in enumerate(anchors):
        next_p, next_y = anchors[idx + 1] if idx + 1 < len(anchors) else (min(3, len(doc) - 1), 40.0)
        for b in doc[pno].get_text("blocks"):
            if b[6] != 0:
                continue
            btxt = re.sub(r"\s+", " ", b[4]).strip()
            if abs(b[1] - y_row) < 15:
                if b[0] < 100 and "studies" in btxt.lower():
                    if "full degree" in btxt.lower():
                        mode = "Full degree studies"
                    elif "partial" in btxt.lower():
                        mode = "Partial (exchange) studies"
                if 130 <= b[0] < 205 or "on a " in btxt.lower() or "non-degree" in btxt.lower():
                    m = re.search(r"(on a [^.…]+level|for non-degree studies)", btxt, re.IGNORECASE)
                    if m:
                        level = m.group(1).strip()

        row_y_max = next_y - 5 if next_p == pno else 590.0
        track_words = [
            w[4] for w in sorted(doc[pno].get_text("words"), key=lambda x: (round(x[1], 1), x[0]))
            if 205 <= w[0] < 278 and (y_row - 4) <= w[1] < row_y_max and w[4] not in ("✓", "?")
        ]
        track = " ".join(track_words).strip(" .")

        cells = {name: [] for _, _, name in CHECKLIST_COLS}
        for scan_p in range(pno, next_p + 1):
            for w in doc[scan_p].get_text("words"):
                wx, wy = (w[0] + w[2]) / 2, w[1]
                if scan_p == 0 and wy < 270:
                    continue
                if scan_p == 3 and w[0] < 390:
                    continue
                if scan_p == pno and wy < y_row - 4:
                    continue
                if scan_p == next_p and wy >= next_y - 5:
                    continue
                if wx < 278:
                    continue
                for x0, x1, cname in CHECKLIST_COLS:
                    if x0 <= wx <= x1:
                        cells[cname].append(w[4])
                        break

        formatted_items = []
        for _, _, cname in CHECKLIST_COLS:
            raw = " ".join(cells[cname]).strip()
            if not raw:
                val = "— (Not required)"
            elif raw in ("✓ m", "✓m"):
                val = "✓m (Mandatory until 15 March)"
            elif raw == "✓":
                val = "✓ (Mandatory until 15 January)"
            else:
                for bad, good in [
                    ("secondar y", "secondary"),
                    ("graduati on", "graduation"),
                    ("certificat e", "certificate"),
                    ("universit y*", "university*"),
                    ("sending/ home", "sending/home"),
                ]:
                    raw = raw.replace(bad, good)
                val = raw
            formatted_items.append(f"  - {cname}: {val}")

        heading = f"### Track: {mode} — {level} — {track}"
        block = heading + "\n" + "\n".join(formatted_items)
        page_rows[pno + 1].append((f"{mode} — {level} — {track}", block))

    results = []
    for p_num in (1, 2, 3):
        headings = [h for h, _ in page_rows[p_num]]
        body = (
            f"## Checklist for Stipendium Hungaricum Applicants 2027-2028 (Page {p_num})\n"
            f"{CHECKLIST_LEGEND}\n\n" + "\n\n".join(b for _, b in page_rows[p_num])
        )
        results.append((p_num, headings, body))

    if len(doc) >= 4:
        p4_lines = [
            re.sub(r"\s+", " ", b[4]).strip()
            for b in doc[3].get_text("blocks")
            if b[6] == 0 and b[0] < 390 and b[4].strip()
        ]
        p4_text = "## Checklist Footnotes & Deadlines\n" + "\n\n".join(p4_lines)
        results.append((4, ["Checklist Footnotes & Deadlines"], clean_prose_text(p4_text)))
    return results


def _is_margin_line(line: dict, page_height: float, repeated: set[str]) -> bool:
    """A PDF line in the top or bottom band whose text (digits ignored) repeats on most pages."""
    y0, y1 = line["bbox"][1] / (page_height or 1.0), line["bbox"][3] / (page_height or 1.0)
    if not (y1 <= MARGIN_BAND or y0 >= 1 - MARGIN_BAND):
        return False
    plain = "".join(ch["c"] for sp in line.get("spans", []) for ch in sp.get("chars", []))
    if any(mark in plain for mark in ("[", "]", "http")):
        # Pieces of a bracketed link are left for the link stripper: dropping one half of "[https://...]" would
        # make the stripper delete everything up to the next "]".
        return False
    rendered = "".join(render_span_text(sp) for sp in line.get("spans", []))
    return margin_key(plain) in repeated or margin_key(rendered) in repeated


def extract_standard_pages(doc: pymupdf.Document, doc_id: str) -> list[tuple[int, list[str], str]]:
    repeated_lines = detect_repeated_margin_lines(doc)
    size_counts = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    txt = s.get("text", "").strip()
                    if len(txt) >= 3:
                        size_counts[round(s["size"], 1)] += len(txt)
    body_size = size_counts.most_common(1)[0][0] if size_counts else 10.0

    pages_out = []
    for pno, page in enumerate(doc, start=1):
        table_rects = []
        if doc_id not in {"ERASMUS_MUNDUS_2027", "FRANCE_EIFFEL_2027"}:
            for tab in page.find_tables().tables:
                grid = tab.extract()
                if len(grid) >= 3 and len(grid[0]) >= 3:
                    table_rects.append(tab.bbox)

        raw_blocks = [b for b in page.get_text("rawdict")["blocks"] if b.get("type") == 0]

        orphan_bullets = []
        for b in raw_blocks:
            b_lines = b.get("lines", [])
            if len(b_lines) == 1:
                txt = "".join(render_span_text(s) for s in b_lines[0].get("spans", [])).strip()
                if txt in BULLET_CHARS:
                    _, by0, bx1, by1 = b_lines[0]["bbox"]
                    orphan_bullets.append(((by0 + by1) / 2, bx1, txt, id(b_lines[0])))

        headings = []
        out_blocks = []
        prev_solo_hdr = None

        for b in raw_blocks:
            raw_lines = []
            for l in b.get("lines", []):
                if any(id(l) == bid for _, _, _, bid in orphan_bullets):
                    continue
                if _is_margin_line(l, page.rect.height, repeated_lines):
                    continue  # a running header/footer piece, dropped before lines are joined
                spans = []
                for s in l.get("spans", []):
                    stxt = render_span_text(s)
                    if stxt.strip():
                        spans.append((s, stxt))
                if not spans:
                    continue
                lx0, ly0, lx1, ly1 = l["bbox"]
                raw_lines.append({"x0": lx0, "y0": ly0, "x1": lx1, "y1": ly1, "yc": (ly0 + ly1) / 2, "spans": spans})

            merged_lines = []
            for rl in raw_lines:
                if merged_lines and abs(rl["yc"] - merged_lines[-1]["yc"]) <= 3.0 and rl["x0"] >= merged_lines[-1]["x1"] - 4.0:
                    merged_lines[-1]["spans"].extend(rl["spans"])
                    merged_lines[-1]["x1"] = max(merged_lines[-1]["x1"], rl["x1"])
                else:
                    merged_lines.append(rl)

            line_items = []
            for ml in merged_lines:
                parts = []
                prev_sx1 = None
                for s, stxt in ml["spans"]:
                    sx0, _, sx1, _ = s["bbox"]
                    gap = prev_sx1 is not None and (sx0 - prev_sx1) > s.get("size", 10.0) * 0.14
                    if gap and parts and not parts[-1].endswith(" ") and not stxt.startswith(
                        (" ", ",", ".", ";", ":", ")", "?")
                    ):
                        parts.append(" ")
                    parts.append(stxt)
                    prev_sx1 = sx1
                ltxt = re.sub(r"\s+", " ", "".join(parts)).strip()
                if not ltxt:
                    continue

                has_left_bullet = any(
                    abs(ml["yc"] - byc) <= 3.5 and -2.0 <= (ml["x0"] - bx1) <= 35.0
                    for byc, bx1, _, _ in orphan_bullets
                )
                if has_left_bullet and not ltxt.startswith(tuple(BULLET_CHARS)):
                    ltxt = f"• {ltxt}"

                max_sz = max(round(s["size"], 1) for s, _ in ml["spans"])
                alpha_spans = [s for s, stxt in ml["spans"] if re.search(r"[A-Za-z]", stxt)]
                all_alpha_bold = bool(alpha_spans) and all(is_span_bold(s) for s in alpha_spans) and not has_left_bullet
                in_table = point_in_rects((ml["x0"] + ml["x1"]) / 2, ml["yc"], table_rects)

                line_items.append({
                    "text": ltxt,
                    "max_sz": max_sz,
                    "all_bold": all_alpha_bold,
                    "has_bullet": has_left_bullet,
                    "in_table": in_table,
                    "y0": ml["y0"],
                    "y1": ml["y1"],
                })

            block_rendered = []
            idx = 0
            block_is_single_hdr = False
            single_hdr_meta = None

            while idx < len(line_items):
                cur = line_items[idx]
                grp_texts = [cur["text"]]
                grp_y0, grp_y1 = cur["y0"], cur["y1"]
                j = idx + 1
                while (
                    j < len(line_items)
                    and not cur["has_bullet"]
                    and not cur["in_table"]
                    and (cur["all_bold"] or cur["max_sz"] >= body_size + 2.5)
                    and abs(line_items[j]["max_sz"] - cur["max_sz"]) <= 0.3
                    and line_items[j]["all_bold"] == cur["all_bold"]
                    and not line_items[j]["has_bullet"]
                    and not re.match(r"^(?:[IVX]+\.|[0-9]+(?:\.[0-9]+)*\.?)\s+[A-Z]", line_items[j]["text"])
                    and not grp_texts[-1].endswith((".", "?", "!"))
                ):
                    grp_texts.append(line_items[j]["text"])
                    grp_y1 = line_items[j]["y1"]
                    j += 1

                combined_text = re.sub(r"\s+", " ", " ".join(grp_texts)).strip()
                wraps_into_prose = (
                    j < len(line_items)
                    and not line_items[j]["all_bold"]
                    and bool(re.match(r"^[a-z]", line_items[j]["text"]))
                )

                is_hdr = (
                    not cur["in_table"]
                    and not wraps_into_prose
                    and classify_heading(combined_text, cur["max_sz"], cur["all_bold"], body_size)
                )

                if is_hdr:
                    is_new_numbered = bool(re.match(r"^(?:[IVX]+\.|[0-9]+(?:\.[0-9]+)*\.?)\s+", combined_text))
                    if (
                        idx == 0
                        and j == len(line_items)
                        and prev_solo_hdr is not None
                        and out_blocks
                        and not is_new_numbered
                        and cur["max_sz"] >= body_size + 2.0
                        and abs(cur["max_sz"] - prev_solo_hdr[0]) <= 0.3
                        and 0 <= (grp_y0 - prev_solo_hdr[1]) <= 24.0
                    ):
                        merged_cover = re.sub(r"\s+", " ", f"{headings[-1]} {combined_text}").strip()
                        headings[-1] = merged_cover
                        out_blocks[-1] = f"\n## {merged_cover}"
                        prev_solo_hdr = (cur["max_sz"], grp_y1)
                        idx = j
                        continue

                    if combined_text not in headings:
                        headings.append(combined_text)
                    block_rendered.append(f"\n## {combined_text}")
                    if idx == 0 and j == len(line_items):
                        block_is_single_hdr = True
                        single_hdr_meta = (cur["max_sz"], grp_y1)
                else:
                    for k in range(idx, j):
                        block_rendered.append(line_items[k]["text"])

                idx = j

            if block_rendered:
                out_blocks.append("\n".join(block_rendered))
                prev_solo_hdr = single_hdr_meta if block_is_single_hdr else None

        cleaned = clean_prose_text("\n\n".join(out_blocks), repeated_lines)
        if doc_id == "ERASMUS_MUNDUS_2027":
            orig_p = 289 + pno
            cleaned = (
                f"[EU Erasmus+ Programme Guide 2027 — Original Page {orig_p} | "
                f"Note: Rules cover EMJM university consortia and EU student scholarship rules]\n" + cleaned
            )
        pages_out.append((pno, headings, cleaned))
    return pages_out


def run_pipeline(fix: bool = True, root: Path = REPO_ROOT, accept: Sequence[str] = ()) -> bool:
    """Run from the repo root (manifest rows store repo-relative paths), then restore the caller's cwd.

    `accept` lists PDF file names a person has reviewed: an untracked one is added to the manifest and a changed
    one gets its new checksum recorded (fix mode only). Every other file must match its recorded checksum.
    """
    if accept and not fix:
        raise ValueError("--accept only works when fixing; drop --check-only to record reviewed files")
    missing = [f for f in accept if not (Path(root) / RAW_DIR / f).is_file()]
    if missing:
        raise ValueError(f"--accept names files that are not in data/raw_calls: {', '.join(missing)}")
    previous = os.getcwd()
    os.chdir(root)
    try:
        return _run_pipeline(fix, tuple(accept))
    finally:
        os.chdir(previous)


def check_provenance(manifest_rows: list[dict], fix: bool, accept: Sequence[str]) -> list[str]:
    """Each listed file must match the checksum recorded when it was reviewed."""
    failures = []
    for row in manifest_rows:
        path, fname = row["filename"], os.path.basename(row["filename"])
        if not os.path.exists(path):
            continue  # reported as a missing file
        actual = file_sha256(path)
        if fix and fname in accept:
            row["sha256"] = actual
        elif not row.get("sha256"):
            failures.append(f"no recorded checksum: {fname} (review it, then run with --fix --accept {fname})")
        elif row["sha256"] != actual:
            failures.append(f"CHANGED since review: {fname} (review it, then run with --fix --accept {fname})")
    return failures


def _run_pipeline(fix: bool, accept: tuple[str, ...] = ()) -> bool:
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CLEAN_JSONL_PATH), exist_ok=True)

    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    manifest_rows, sync_notes = sync_manifest_with_disk(manifest_rows, fix=fix, accept=accept)
    for n in sync_notes:
        print(f"  [SYNC] {n}")
    provenance_failures = check_provenance(manifest_rows, fix, accept)
    for n in provenance_failures:
        print(f"  [PROVENANCE] {n}")

    total_pages = 0
    ready_docs = 0
    pages_by_program = Counter()
    records = []
    skipped_toc: list[str] = []
    skipped_by_review: list[str] = []
    excluded = load_excluded_pages(known_docs={r["doc_id"] for r in manifest_rows})

    for row in manifest_rows:
        path = row["filename"]
        if not os.path.exists(path):
            print(f"  [ERROR] Missing file for {row['doc_id']}: {path}")
            continue

        # Reviewed files are never rewritten here (that would change their checksum); new files are compressed
        # when accepted.
        for c_note in compress_bloated_pdf(path, fix=False):
            print(f"  [MEDIA] {c_note}")

        doc = pymupdf.open(path)
        n_pages = len(doc)
        raw_texts = [p.get_text("text").strip() for p in doc]
        avg_chars = sum(len(t) for t in raw_texts) // max(n_pages, 1)

        if row["doc_id"] == "STIP_HUNG_CHECKLIST_2027_28":
            extracted = extract_checklist_pages(doc)
        else:
            extracted = extract_standard_pages(doc, row["doc_id"])
        doc.close()

        if n_pages > 0 and avg_chars >= 200:
            ready_docs += 1
        total_pages += n_pages
        pages_by_program[row["program_id"]] += n_pages

        missing = excluded.get(row["doc_id"], set()) - {pno for pno, _, _ in extracted}
        if missing:
            raise ValueError(f"{EXCLUDED_PAGES_PATH}: {row['doc_id']} has no page(s) {sorted(missing)}")
        for pno, headings, text in extracted:
            if pno in excluded.get(row["doc_id"], set()):
                skipped_by_review.append(f"{row['doc_id']} p{pno}")
                continue
            text, n_toc = strip_toc_lines(text)
            if n_toc and len(text) < TOC_MIN_KEEP_CHARS:
                skipped_toc.append(f"{row['doc_id']} p{pno}")
                continue
            text = text.translate(LIGATURES)
            records.append({
                "doc_id": row["doc_id"],
                "program_id": row["program_id"],
                "country_region": row["country_region"],
                "application_cycle": row["application_cycle"],
                "cycle_status": row["cycle_status"],
                "deadline_date": row["deadline_date"],
                "doc_type": row["doc_type"],
                "title": row["title"],
                "is_2026": row["is_2026"].strip().lower() == "true",
                "page_number": pno,
                "source_page_label": f"p. {289 + pno}" if row["doc_id"] == "ERASMUS_MUNDUS_2027" else f"p. {pno}",
                "detected_headings": headings,
                "clean_text": text,
            })

    if fix and not provenance_failures:
        with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
            w.writeheader()
            w.writerows(manifest_rows)

        with open(CLEAN_JSONL_PATH, "w", encoding="utf-8") as out_f:
            out_f.writelines(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)

    # Dynamic quality checks across every document and record
    count_2026 = sum(1 for r in manifest_rows if r["is_2026"].strip().lower() == "true")
    pct_2026 = (count_2026 / max(len(manifest_rows), 1)) * 100
    bad_urls = sum(len(re.findall(r"\[\s*https?://", r["clean_text"])) for r in records)
    bad_hdrs = sum(len(re.findall(r"\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}", r["clean_text"])) for r in records)
    bad_hyph = sum(len(re.findall(r"[A-Za-z]-\n[a-z]", r["clean_text"])) for r in records)
    glued_caps = sum(1 for r in records for w in re.findall(r"[A-Z]{14,}", r["clean_text"]) if w not in LONG_CAPS_WORDS)
    weird_glyphs = sum(len(re.findall(r"[\ue000-\uf8ff\ufffd]", r["clean_text"])) for r in records)

    hd_by_doc = Counter()
    for r in records:
        hd_by_doc[r["doc_id"]] += len(r["detected_headings"])

    disk_files = {f for f in os.listdir(RAW_DIR) if not f.startswith(".")}
    manifest_files = {os.path.basename(r["filename"]) for r in manifest_rows}
    orphans = disk_files - manifest_files

    print(f"\n  Documents verified : {ready_docs}/{len(manifest_rows)} | Clean pages: {len(records)}/{total_pages}"
          f" ({len(skipped_toc)} table-of-contents pages and {len(skipped_by_review)} reviewed pages left out)")
    print(f"  2026 freshness     : {count_2026}/{len(manifest_rows)} ({pct_2026:.1f}% — requires >= 30%)")
    print(f"  Anomalies          : orphans={len(orphans)}, urls={bad_urls}, web_hdrs={bad_hdrs}, hyph={bad_hyph}, glued_caps={glued_caps}, weird_glyphs={weird_glyphs}")

    low_hd_docs = [r["doc_id"] for r in manifest_rows if hd_by_doc[r["doc_id"]] < 2]
    if low_hd_docs:
        print(f"  [WARN] Low heading count (<2): {low_hd_docs}")

    passed = (
        ready_docs == len(manifest_rows)
        and len(records) + len(skipped_toc) + len(skipped_by_review) == total_pages
        and pct_2026 >= 30.0
        and not orphans
        and bad_urls == 0
        and bad_hdrs == 0
        and bad_hyph == 0
        and glued_caps == 0
        and weird_glyphs == 0
        and not low_hd_docs
        and not provenance_failures
    )
    print(f"  GATE RESULT        : {'PASSED' if passed else 'FAILED'}")
    return passed


def main():
    parser = argparse.ArgumentParser(description="Unified PDF ingestion, auto-repair, and RAG verification pipeline")
    parser.add_argument("--check-only", action="store_true", help="Audit without modifying files or rewriting outputs")
    parser.add_argument("--accept", nargs="+", default=[], metavar="FILE",
                        help="PDF file names you have reviewed: record their checksums (and add untracked ones)")
    args = parser.parse_args()
    try:
        ok = run_pipeline(fix=not args.check_only, accept=args.accept)
    except ValueError as e:
        parser.error(str(e))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
