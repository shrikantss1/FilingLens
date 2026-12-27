"""Read EDGAR filing HTML with Docling, after two repairs it needs.

1. EDGAR HTML marks headings with styling, not heading tags, so Docling finds no sections.
   promote_headings() turns short, entirely bold blocks outside tables into real headings,
   and also short blocks that start with "PART I" or "Item 1A." even when they are not bold
   (some filers, such as JPMorgan and Walmart, do not bold them). A PART or Item line that only
   repeats the section we are already in is a running page header (Microsoft puts "PART II" and
   "Item 8" at the top of every page) and is removed:
   PART -> <h2>, Item -> <h3>, everything else (notes, statement titles, subsections) -> <h4>.
   (<h1> is avoided: Docling reads the first one as the document title, not a section.)
   Bold lines that follow one another, such as a statement's three title lines
   ("3M Company", "Consolidated Statement of Cash Flows", "Years ended December 31"), are merged
   into one heading, so the statement's name is not lost.
   The chunker then knows which Item and section each chunk is in.
2. Tables carry layout columns that hold only "$" signs or nothing, and "%" or ")" in cells of
   their own. clean_tables() merges those into the number beside them and removes the empty
   columns and rows, so a table reads like its PDF version: a label column plus the years.
"""
import re
from io import BytesIO

from bs4 import BeautifulSoup, NavigableString

BOLD_STYLE = re.compile(r"font-weight\s*:\s*(bold|bolder|[6-9]00)", re.I)
BLOCKS = {"p", "div"}
NESTED = {"p", "div", "table", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6"}
NOT_HEADINGS = re.compile(r"^(table of contents|\(?continued\)?|[\d\W]+|page \d+.*)$", re.I)
PART = re.compile(r"^part\s+[ivx]+\b", re.I)
ITEM = re.compile(r"^item\s*\d+[ab]?\b", re.I)
MAX_WORDS, MAX_CHARS = 20, 180
MAX_STRUCTURAL_WORDS = 14  # an Item or PART line is short; a sentence that starts with "Item 1A" is not


def clean_text(text):
    return " ".join(text.replace("\xa0", " ").split())


def _is_bold(text_node, block):
    """True if the text sits inside a bold tag or a bold style, up to its block."""
    for parent in text_node.parents:
        if parent is block.parent:
            return False
        if parent.name in ("b", "strong") or BOLD_STYLE.search(parent.get("style") or ""):
            return True
    return False


def _section_key(text):
    """('part', 'part ii') or ('item', 'item 8') for a PART or Item line."""
    if PART.match(text):
        return "part", PART.match(text).group(0).lower()
    return "item", re.sub(r"\s+", " ", ITEM.match(text).group(0).lower()).replace("item", "item ").replace("  ", " ")


def heading_level(text):
    """The heading tag number: 2 for PART, 3 for Item, 4 for any other heading."""
    if PART.match(text):
        return 2
    return 3 if ITEM.match(text) else 4


def looks_like_heading(text):
    return (3 <= len(text) <= MAX_CHARS and len(text.split()) <= MAX_WORDS
            and not NOT_HEADINGS.match(text))


def promote_headings(html):
    """Return the HTML (bytes) with bold-only blocks outside tables rewritten as <h2>/<h3>/<h4>."""
    soup = BeautifulSoup(html, "lxml")
    active = {"part": None, "item": None}
    for block in soup.find_all(BLOCKS):
        if block.find(NESTED) or block.find_parent("table"):
            continue  # only the innermost block of text, and never table contents
        texts = [t for t in block.find_all(string=True) if isinstance(t, NavigableString) and clean_text(t)]
        if not texts:
            continue
        text = clean_text(block.get_text(" "))
        structural = bool(PART.match(text) or ITEM.match(text)) and len(text.split()) <= MAX_STRUCTURAL_WORDS
        if not (structural or all(_is_bold(t, block) for t in texts)):
            continue
        if structural:
            kind, key = _section_key(text)
            if active[kind] == key:
                block.decompose()  # a running page header repeating the current section
                continue
            active[kind] = key
            if kind == "part":
                active["item"] = None
        if looks_like_heading(text):
            block.name = f"h{heading_level(text)}"
            block.attrs = {}
            block.string = text
    merge_adjacent_headings(soup)
    return str(soup).encode("utf-8")


def _next_tag(tag):
    sibling = tag.next_sibling
    while sibling is not None and not getattr(sibling, "name", None):
        if clean_text(str(sibling)):
            return None  # text between them: not adjacent
        sibling = sibling.next_sibling
    return sibling


def merge_adjacent_headings(soup):
    """Join consecutive plain headings (<h4>) into one, if the result is still a plausible heading."""
    for heading in soup.find_all("h4"):
        if heading.parent is None:
            continue  # already merged into the previous one
        while True:
            following = _next_tag(heading)
            if following is None or following.name != "h4":
                break
            joined = clean_text(f"{heading.get_text(' ')} {following.get_text(' ')}")
            if not looks_like_heading(joined):
                break
            heading.string = joined
            following.decompose()


def fiscal_focus(raw):
    """(fiscal year, fiscal period) a filing states about itself, from its XBRL cover tags.

    For example (2027, "Q3") for Walmart's quarter ending 2026-10-31. Either is None if absent.
    The calendar year of the period end is not the fiscal year for most companies with a year end
    other than December, and the dataset labels filings by fiscal year.
    """
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw

    def tag(name):
        match = re.search(rf'name="dei:{name}"[^>]*>(.*?)</ix:nonNumeric>', text, re.S)
        return clean_text(re.sub(r"<[^>]+>", " ", match.group(1))) if match else None

    year, period = tag("DocumentFiscalYearFocus"), tag("DocumentFiscalPeriodFocus")
    return (int(year) if year and year.isdigit() else None), (period or None)


def item_of(headings):
    """'Item 7' from a chunk's heading path, or None."""
    for heading in headings or []:
        match = re.match(r"item\s*(\d+[ab]?)\b", heading, re.I)
        if match:
            return f"Item {match.group(1).upper()}"
    return None


# --- tables

def clean_table(table):
    """Merge '$', '%' and ')' cells into their neighbours and drop empty columns and rows.

    Works on a Docling TableItem in place and returns True if it changed anything.
    """
    data = table.data
    cells = data.table_cells
    before = (data.num_rows, data.num_cols)

    for row in {c.start_row_offset_idx for c in cells}:
        in_row = sorted((c for c in cells if c.start_row_offset_idx == row), key=lambda c: c.start_col_offset_idx)
        last_text = None
        for cell in in_row:
            text = cell.text.strip()
            if text in (")", "%") and last_text is not None:
                last_text.text += text  # (1,577 + ) -> (1,577)
                cell.text = ""
            elif text == "$":
                cell.text = ""
            elif text:
                last_text = cell

    def empty_cols(c):
        return all(not x.text.strip() for x in cells
                   if x.start_col_offset_idx <= c < x.end_col_offset_idx and x.col_span == 1)

    def empty_rows(r):
        return all(not x.text.strip() for x in cells
                   if x.start_row_offset_idx <= r < x.end_row_offset_idx and x.row_span == 1)

    keep_cols = [c for c in range(data.num_cols) if not empty_cols(c)]
    keep_rows = [r for r in range(data.num_rows) if not empty_rows(r)]
    if not keep_cols or not keep_rows:
        return False
    if (len(keep_rows), len(keep_cols)) == before:
        return False

    def remap(start, end, kept):
        lo = sum(1 for k in kept if k < start)
        hi = sum(1 for k in kept if k < end)
        return lo, hi

    new_cells = []
    for cell in cells:
        c0, c1 = remap(cell.start_col_offset_idx, cell.end_col_offset_idx, keep_cols)
        r0, r1 = remap(cell.start_row_offset_idx, cell.end_row_offset_idx, keep_rows)
        if c1 <= c0 or r1 <= r0:
            continue  # the cell sat only in removed columns or rows, and was empty
        cell.start_col_offset_idx, cell.end_col_offset_idx, cell.col_span = c0, c1, c1 - c0
        cell.start_row_offset_idx, cell.end_row_offset_idx, cell.row_span = r0, r1, r1 - r0
        new_cells.append(cell)
    data.table_cells = new_cells
    data.num_cols, data.num_rows = len(keep_cols), len(keep_rows)
    return True


def clean_tables(doc):
    """Clean every table of a DoclingDocument. Returns how many changed."""
    return sum(clean_table(t) for t in doc.tables)


def chunk_filing(doc, chunker):
    """Chunk a parsed filing. Each row is as for PDFs (pages is empty for HTML) plus its Item."""
    from filinglens.chunking import chunk_rows

    for row in chunk_rows(chunker, doc):
        row["item"] = item_of(row["headings"])
        yield row


def parse_filing_html(raw, name="filing.html"):
    """EDGAR filing HTML (bytes) to a DoclingDocument with headings and clean tables."""
    from docling.datamodel.base_models import DocumentStream
    from docling.document_converter import DocumentConverter

    stream = DocumentStream(name=name, stream=BytesIO(promote_headings(raw)))
    doc = DocumentConverter().convert(stream).document
    clean_tables(doc)
    return doc
