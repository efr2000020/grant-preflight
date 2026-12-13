import csv
import json
import os
import re
from collections import Counter
import pymupdf

MANIFEST_PATH = "data/corpus_manifest.csv"
OUTPUT_PATH = "data/processed/clean_pages.jsonl"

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


def repair_hyphens(text: str) -> str:
    def _repl(match: re.Match) -> str:
        left, right = match.group(1), match.group(2)
        if left.lower() in KEEP_HYPHEN_PREFIXES:
            return f"{left}-{right}"
        return f"{left}{right}"

    return re.sub(r"\b([A-Za-z]{2,})-\n([a-z]{2,})\b", _repl, text)


def clean_prose_text(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u202f", " ")
    # 1. Strip complete and page-split inline bracketed URLs BEFORE hyphen repair
    text = re.sub(r"\[\s*https?://[^\]]*\]", "", text, flags=re.DOTALL)
    text = re.sub(r"\[\s*https?://[^\]]*$", "", text, flags=re.DOTALL)
    text = re.sub(r"^\s*[A-Za-z0-9/_?=&%.#-]+\]", "", text)
    # 2. Strip browser print headers/footers, page counters, and UI buttons
    text = re.sub(r"^\s*\d{1,2}/\d{1,2}/\d{2},\s*\d{1,2}:\d{2}\s*[AP]M.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*https?://\S+\s+\d+/\d+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*page\s+\d+\s*/\s*\d+\s*$", "", text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r"^\s*Ask your question\s*$", "", text, flags=re.MULTILINE | re.IGNORECASE)
    # 3. Repair line-wrap hyphens and normalize whitespace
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
        if prev_x1 is not None and (x0 - prev_x1) > gap_thresh:
            if out and not out[-1].endswith(" ") and c != " ":
                out.append(" ")
        out.append(c)
        prev_x1 = x1
    return "".join(out)


def extract_checklist_pages(doc: pymupdf.Document) -> list[tuple[int, list[str], str]]:
    anchors = []
    for pno in range(3):
        for w in doc[pno].get_text("words"):
            if (pno > 0 or w[1] >= 270) and 285 <= w[0] <= 302 and w[4] == "✓":
                anchors.append((pno, w[1]))
    anchors.sort()

    page_rows = {1: [], 2: [], 3: []}
    mode, level = "", ""

    for idx, (pno, y_row) in enumerate(anchors):
        next_p, next_y = anchors[idx + 1] if idx + 1 < len(anchors) else (3, 40.0)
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
                    m = re.search(r"(on a [^.…]+level|for non-degree studies)", btxt, re.I)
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

    p4_lines = [
        re.sub(r"\s+", " ", b[4]).strip()
        for b in doc[3].get_text("blocks")
        if b[6] == 0 and b[0] < 390 and b[4].strip()
    ]
    p4_text = "## Checklist Footnotes & Deadlines\n" + "\n\n".join(p4_lines)
    results.append((4, ["Checklist Footnotes & Deadlines"], clean_prose_text(p4_text)))
    return results


def is_span_bold(span: dict) -> bool:
    return "bold" in span.get("font", "").lower() or bool(span.get("flags", 0) & 16)


def classify_heading(text: str, max_sz: float, all_alpha_bold: bool, body_size: float) -> bool:
    if len(text) < 3 or len(text) > 140 or not re.search(r"[A-Za-z]", text):
        return False
    if text.strip().lower() in SKIP_EXACT_HEADERS:
        return False
    # Reject Table-of-Contents dot-leader lines (e.g., '1. Section ........ 13')
    if re.search(r"\.{3,}\s*\d+\s*$", text):
        return False
    if text.startswith(("http", "www.", "12/13/26", "*", "(", "•", "➢", "▪", "-", "–")):
        return False
    if not (text[0].isupper() or text[0].isdigit()):
        return False
    if re.match(r"^(?:[a-z]\)|[ivx]+\)|o\s+)\S*", text):
        return False
    if re.match(r"^(?:page\s*)?\d+(?:\s*/\s*\d+)?$", text, re.I):
        return False
    if "=" in text or "@" in text or text.endswith((".", ",", ";")):
        return False

    words = text.split()
    if text.endswith(":"):
        # Only allow trailing colon for explicit bold/elevated section headers
        if not (all_alpha_bold and (max_sz >= body_size + 1.5 or text[:-1].isupper()) and len(words) <= 13):
            return False

    if words[-1].lower().strip("():") in TRAILING_CONNECTORS:
        return False

    # 1. Visually larger heading (require bold unless >= +2.5pt display heading)
    if max_sz >= body_size + 2.5 or (all_alpha_bold and max_sz >= body_size + 1.2):
        return len(words) <= 22

    # 2. Bold numbered section heading ('1. Conduct', '1.1 Changes', 'II. Program')
    is_numbered = bool(re.match(r"^(?:[IVX]+\.|[0-9]+(?:\.[0-9]+)*\.?)\s+[A-Z]", text))
    if is_numbered and all_alpha_bold:
        return len(words) <= 22

    # 3. Standalone all-bold subheading at body size
    if all_alpha_bold and max_sz >= body_size - 0.2 and len(words) <= 13:
        return True

    return False


def point_in_rects(xc: float, yc: float, rects: list[tuple[float, float, float, float]]) -> bool:
    return any(x0 - 2 <= xc <= x1 + 2 and y0 - 2 <= yc <= y1 + 2 for x0, y0, x1, y1 in rects)


def extract_standard_pages(doc: pymupdf.Document, doc_id: str) -> list[tuple[int, list[str], str]]:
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
        # Detect multi-column data tables so table cell labels aren't promoted to document headings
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
                    bx0, by0, bx1, by1 = b_lines[0]["bbox"]
                    orphan_bullets.append(((by0 + by1) / 2, bx1, txt, id(b_lines[0])))

        headings = []
        out_blocks = []
        prev_solo_hdr = None  # (max_sz, y1) for merging stacked cover-title blocks

        for b in raw_blocks:
            raw_lines = []
            for l in b.get("lines", []):
                if any(id(l) == bid for _, _, _, bid in orphan_bullets):
                    continue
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

            # Pre-compute text & style per line
            line_items = []
            for ml in merged_lines:
                parts = []
                prev_sx1 = None
                for s, stxt in ml["spans"]:
                    sx0, _, sx1, _ = s["bbox"]
                    if prev_sx1 is not None and (sx0 - prev_sx1) > s.get("size", 10.0) * 0.14:
                        if parts and not parts[-1].endswith(" ") and not stxt.startswith((" ", ",", ".", ";", ":", ")", "?")):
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

            # Group wrapped multi-line bold/display candidates before heading classification
            block_rendered = []
            idx = 0
            block_is_single_hdr = False
            single_hdr_meta = None

            while idx < len(line_items):
                cur = line_items[idx]
                # Combine contiguous bold/large lines in the same block (catches wrapped headings & wrapped bold sentences alike)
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

                # Guard against bold lead-in sentence wrapping into lowercase non-bold prose (e.g. 'Important: The Fulbright...')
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
                    # Merge stacked cover-title blocks (e.g. 2-3 separate blocks forming one H1 title)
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

        cleaned = clean_prose_text("\n\n".join(out_blocks))
        if doc_id == "ERASMUS_MUNDUS_2027":
            orig_p = 289 + pno
            cleaned = (
                f"[EU Erasmus+ Programme Guide 2027 — Original Page {orig_p} | "
                f"Note: Rules cover EMJM university consortia and EU student scholarship rules]\n" + cleaned
            )
        pages_out.append((pno, headings, cleaned))
    return pages_out


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    total_records = 0
    with open(OUTPUT_PATH, "w", encoding="utf-8") as out_f:
        for row in manifest:
            doc = pymupdf.open(row["filename"])
            if row["doc_id"] == "STIP_HUNG_CHECKLIST_2027_28":
                extracted = extract_checklist_pages(doc)
            else:
                extracted = extract_standard_pages(doc, row["doc_id"])
            doc.close()

            for pno, headings, text in extracted:
                record = {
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
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_records += 1

    print(f"Wrote {total_records} clean page records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
