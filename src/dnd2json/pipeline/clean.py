"""Stage 2: clean the stage-1 blocks so later stages can trust their text and order.

load_blocks() reads a blocks CSV; clean_blocks() then runs these steps, in this order:
  1. text repair: OCR digit errors fixed ("1Oth" -> "10th"), lines unwrapped, missing
     spaces added. The text with its original line breaks is kept in `raw_text`, because
     tables need them;
  2. reading order (text-layer PDFs only): two-column pages read column by column;
  3. drop caps glued back onto their word ("C" + "haotic" -> "Chaotic");
  4. junk removed (page numbers, stray marks, OCR fragments of artwork);
  5. level lines split off the paragraph they were glued to;
and finally renumbers block_idx in the new order.
"""

import math
import re

import pandas as pd

from dnd2json.errors import NoBlocksError
from dnd2json.pipeline import patterns

# --- Reading order ------------------------------------------------------------------------
# A block belongs to the left column if it ends before the page middle (plus this slack),
# to the right column if it starts after the middle (minus slack), otherwise it spans both.
COLUMN_SLACK_PT = 15

# --- Junk ---------------------------------------------------------------------------------
MIN_ALNUM_CHARS = 4         # fewer letters/digits than this: a fragment, not content
OCR_JUNK_SCORE = 0.6        # OCR blocks below this confidence...
OCR_JUNK_MAX_CHARS = 40     # ...and shorter than this are artwork read as text

# --- Drop caps ----------------------------------------------------------------------------
DROP_CAP_MAX_CHARS = 2      # "C", "D" (sometimes with a stray mark)
DROP_CAP_SIZE_RATIO = 1.8   # a drop cap is far bigger than body text (90 pt vs 9 pt)

# Blocks this long count as paragraphs when finding the body text size.
PARAGRAPH_MIN_CHARS = 80


def load_blocks(csv_path) -> pd.DataFrame:
    """Read a stage-1 blocks CSV into a DataFrame.

    Text columns keep empty cells as "" (not NaN), for easy string operations.
    Coordinates, font_size and ocr_score become floats (NaN where empty); is_bold and
    is_italic become 0/1 integers.

    Raises:
        NoBlocksError: the CSV has no rows.
    """
    df = pd.read_csv(csv_path, keep_default_na=False, encoding="utf-8")
    if df.empty:
        raise NoBlocksError(f"{csv_path} has no blocks")
    # Numeric columns that may contain "" (OCR rows have no bold flag, etc.).
    for column in ["x0", "y0", "x1", "y1", "font_size", "ocr_score"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ["is_bold", "is_italic"]:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)
    df["text"] = df["text"].astype(str)
    return df


def estimate_body_font_size(df: pd.DataFrame) -> float:
    """Estimate the font size of normal paragraph text in this document, in whole points.

    Among blocks of at least PARAGRAPH_MIN_CHARS characters (all blocks, if none is that
    long), the rounded size covering the most characters wins: headings and tables are
    rarer and shorter, so they can't. Returns NaN if no block has a font size.
    """

    paragraphs = df[df["text"].str.len() >= PARAGRAPH_MIN_CHARS].dropna(subset=["font_size"])
    #checking if paragrarphs were too short - formatting issues, /n's everywhere, etc.
    if paragraphs.empty:
        paragraphs = df.dropna(subset=["font_size"])
    #if nothing - nan.
    if paragraphs.empty:
        return float("nan")
    #should take a look at the monotony of the fonts, maybe rounding is unneeded
    chars_per_size = (paragraphs["text"].str.len().groupby(paragraphs["font_size"].round()).sum())
    return float(chars_per_size.idxmax())


# =========================================================================================
# Reading order
# =========================================================================================
def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Reorder blocks page by page into two-column reading order.

    Many PDFs store their content in reading order already, but some store the right
    column first (e.g. "Schools of Reawakening & Hemomancy"). Rebuilding the order from
    positions fixes both:
      - the column middle is the centre of the page's text, not of the paper;
      - walk the page top to bottom;
      - a block spanning both columns (a title, a full-width table) closes a "band";
      - inside a band, read the whole left column, then the whole right column.
    clean_blocks() calls this for text-layer PDFs only: OCR blocks already come in the
    layout model's reading order.
    """
    #TODO:CHECK THE OCR SETTINGS IF I CAN SET IT UP ANY DIFFERENTLY SO IT IS DONE AUTOMATICALLY
    ordered_pages = []
    for _, page in df.groupby("page", sort=True):
        middle = (page["x0"].min() + page["x1"].max()) / 2
        left = page["x1"] <= middle + COLUMN_SLACK_PT
        right = page["x0"] >= middle - COLUMN_SLACK_PT
        column = pd.Series("span", index=page.index)
        column[left] = "left"
        column[right & ~left] = "right"

        page = page.assign(_column=column).sort_values("y0", kind="stable")
        bands, current = [], []
        for idx, row in page.iterrows():
            if row["_column"] == "span":
                # A narrow title right above a full-width table ("Destructive Spell Table")
                # belongs to the table, not to its column: move it into the span band.
                captions = []
                while current and _is_caption_of(page, current, current[-1], row):
                    captions.insert(0, current.pop())
                bands.append(current)
                bands.append(captions + [idx])
                current = []
            else:
                current.append(idx)
        bands.append(current)

        order = []
        for band in bands:
            band_rows = page.loc[band]
            order += list(band_rows[band_rows["_column"] != "right"].index)  # left (and span)
            order += list(band_rows[band_rows["_column"] == "right"].index)
        ordered_pages.append(page.loc[order].drop(columns="_column"))
    return pd.concat(ordered_pages)


CAPTION_MAX_GAP_PT = 30  # a caption sits at most this far above what it captions


def _is_caption_of(page, band, idx, span_row) -> bool:
    """Is block `idx` a caption sitting directly above the full-width block `span_row`?

    True if it's close above it and lower than everything in the other column, i.e.
    nothing in the band is read after it anyway, so moving it can't break the columns.
    """
    block = page.loc[idx]
    if span_row["y0"] - block["y1"] > CAPTION_MAX_GAP_PT:
        return False
    others = page.loc[[i for i in band if page.loc[i, "_column"] != block["_column"]]]
    return others.empty or block["y0"] >= others["y1"].max()


# =========================================================================================
# Junk
# =========================================================================================
def is_junk_block(row) -> bool:
    """True for a block that isn't content.

    That is: fewer than MIN_ALNUM_CHARS letters/digits (page numbers, stray marks), or an
    OCR block that is both low-confidence (< OCR_JUNK_SCORE) and short
    (< OCR_JUNK_MAX_CHARS characters): artwork read as text.
    """
    text = row["text"]
    if sum(c.isalnum() for c in text) < MIN_ALNUM_CHARS:  # page numbers, stray marks
        return True
    if row["source"] == "ocr":
        score = row["ocr_score"]
        if pd.notna(score) and score < OCR_JUNK_SCORE and len(text) < OCR_JUNK_MAX_CHARS:
            return True
    return False


# =========================================================================================
# Drop caps
# =========================================================================================
def merge_drop_caps(df: pd.DataFrame, body_size: float) -> pd.DataFrame:
    """Glue a giant first letter onto the paragraph that follows it.

    Text-layer PDFs store a decorative drop cap as its own block: "C" (90 pt), then
    "haotic power churns..." (9 pt). A block counts as a drop cap if it is at most
    DROP_CAP_MAX_CHARS characters starting with a capital letter, at least
    DROP_CAP_SIZE_RATIO times the body size, and the next block starts in lower case.
    Only the letter is kept (a stray mark next to it is dropped); the drop cap's own row
    disappears.
    """
    rows = df.to_dict("records")
    merged, skip_next = [], False
    for i, row in enumerate(rows):
        if skip_next:
            skip_next = False
            continue
        next_row = rows[i + 1] if i + 1 < len(rows) else None
        text = row["text"].strip()
        is_cap = (
            next_row is not None
            and 0 < len(text) <= DROP_CAP_MAX_CHARS
            and text[0].isalpha() and text[0].isupper()
            and pd.notna(row["font_size"]) and not math.isnan(body_size)
            and row["font_size"] >= body_size * DROP_CAP_SIZE_RATIO
            and next_row["text"][:1].islower()
        )
        if is_cap:
            next_row = dict(next_row)
            next_row["text"] = text[0] + next_row["text"]
            next_row["raw_text"] = text[0] + next_row["raw_text"]
            merged.append(next_row)
            skip_next = True
        else:
            merged.append(row)
    return pd.DataFrame(merged, columns=df.columns)


# =========================================================================================
# Text repair
# =========================================================================================
def repair_ocr_digits(text: str) -> str:
    """Fix OCR misreads in numbers: "1Oth" -> "10th", "6oft" -> "60ft", "1 4th" -> "14th".

    These break level detection and distances; the regexes are in patterns.py.
    """
    text = patterns.OCR_O_IN_NUMBER.sub("0", text)
    text = patterns.OCR_O_BEFORE_UNIT.sub("0", text)
    text = patterns.OCR_SPLIT_ORDINAL.sub(r"1\1", text)
    return text


def unwrap_lines(text: str) -> str:
    """Join the visual lines of a paragraph into one line of text.

    PDFs break paragraphs into lines to fit the column. Every bullet (also one inside a
    line, as OCR leaves them) starts its own line, written "• "; a word hyphenated
    across lines is rejoined ("some-\\nthing" -> "something"); empty lines are dropped.
    """
    text = patterns.HYPHEN_BREAK.sub("", text)
    text = patterns.INLINE_BULLET.sub("\n• ", text)
    lines = [line.strip() for line in text.split("\n")]
    out = []
    for line in lines:
        if not line:
            continue
        if out and not line.startswith("•"):
            out[-1] += " " + line
        else:
            out.append(line)
    return "\n".join(out)


def normalize_text(text: str) -> str:
    """Text in the shape every later stage expects.

    OCR digit repair, then unwrapping, then a space after sentence punctuation where one
    is missing ("crowds.Where"), runs of spaces/tabs collapsed, ends stripped. The
    classifier's training text goes through this too, so both look the same.
    """
    text = repair_ocr_digits(text)
    text = unwrap_lines(text)
    text = patterns.MISSING_SPACE.sub(" ", text)
    return re.sub(r"[ \t]+", " ", text).strip()  # collapse runs of spaces, keep newlines


def split_level_lines(df: pd.DataFrame) -> pd.DataFrame:
    """Split "3rd-level X feature You learn..." into the level line and the paragraph.

    Text-layer PDFs set the level line in the body font, so PyMuPDF puts it in the same
    block as the paragraph after it. Two rows make the level line visible to roles.py.
    Both new rows copy the other columns of the original; their raw_text is set to their
    new text (the original line breaks are not kept). A block that is only a level line
    is left as it is.
    """
    rows = []
    for row in df.to_dict("records"):
        match = patterns.LEADING_LEVEL_LINE.match(row["text"])
        if match and match.end() < len(row["text"]):
            rows.append({**row, "text": match.group().strip(), "raw_text": match.group().strip()})
            rest = row["text"][match.end():].strip()
            rows.append({**row, "text": rest, "raw_text": rest})
        else:
            rows.append(row)
    return pd.DataFrame(rows, columns=df.columns)


# =========================================================================================
# Stage entry point
# =========================================================================================
def clean_blocks(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run all cleaning steps (see the module docstring) on a copy of `df`.

    Returns:
        (cleaned blocks, stats). stats holds blocks_in, drop_caps_merged, junk_dropped,
        level_lines_split, blocks_out and estimate_body_font_size (needed by roles.py).

    Raises:
        NoBlocksError: every block was junk.
    """
    df = df.copy()
    source = df["source"].iloc[0]
    df["raw_text"] = df["text"].map(repair_ocr_digits)
    df["text"] = df["text"].map(normalize_text)
    stats = {"blocks_in": len(df)}

    if source == "text":
        df = reorder_columns(df)

    body_size = estimate_body_font_size(df)
    before = len(df)
    df = merge_drop_caps(df.reset_index(drop=True), body_size)
    stats["drop_caps_merged"] = before - len(df)

    junk = df.apply(is_junk_block, axis=1)
    stats["junk_dropped"] = int(junk.sum())
    df = df[~junk].reset_index(drop=True)
    if df.empty:
        raise NoBlocksError("every block was junk")

    before = len(df)
    df = split_level_lines(df)
    stats["level_lines_split"] = len(df) - before

    df["block_idx"] = range(len(df))  # new reading order
    stats["blocks_out"] = len(df)
    stats["body_font_size"] = body_size
    return df, stats
