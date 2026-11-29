"""End-to-end check: compare pipeline output (data/output/) with hand-written expected
results (data/expected/).

classifier/evaluate.py scores one component (the classifier) on labelled blocks. This
module scores the whole pipeline: per document, are the subclasses, classes,
descriptions, features and levels right?

Expected files live in data/expected/<pdf name>.json and list only what matters (names,
class, levels, and how each text starts), so formatting differences don't count as
errors. Write them from the PDF, never from the pipeline's output: otherwise they
repeat its mistakes. Names are compared with structure.names_match (ignores casing,
punctuation and small OCR typos).
"""

import difflib
import json
import re
from pathlib import Path

from dnd2json import config
from dnd2json.pipeline.structure import names_match

# Texts "start the same" from this similarity on (0..1), to tolerate OCR typos.
START_MATCH_RATIO = 0.9


def _normalize_for_comparison(text: str) -> str:
    """Lower case, straight quotes, single spaces, stripped: the form texts are compared in."""
    text =text.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def text_starts_with(actual: str, expected: str) -> bool:
    """True if `actual` begins with `expected`, exactly or at least START_MATCH_RATIO
    similar, compared over the length of `expected` after _normalize_for_comparison().

    An empty `expected` means "expect no text": True only if `actual` is empty too.
    """
    actual, expected = _normalize_for_comparison(actual), _normalize_for_comparison(expected)
    if not expected:  # otherwise the empty prefix of any text would match
        return not actual
    head = actual[:len(expected)]
    similarity = difflib.SequenceMatcher(None, head, expected).ratio()
    return head == expected or similarity >= START_MATCH_RATIO


def score_document(actual: dict, expected: dict) -> dict:
    """Score one output document against its expected file.

    Subclasses and features are matched by name (names_match). A missing subclass counts
    all its expected features as missing.

    Returns:
        Counts: subclasses (expected), subclasses_found, class_ok, description_ok,
        features_expected, features_actual (output features of matched subclasses),
        features_found, levels_ok, texts_ok; plus `problems`, one readable line per
        mismatch (missing, unexpected or wrong item).
    """
    score = {"subclasses": 0, "subclasses_found": 0, "class_ok": 0, "description_ok": 0,
             "features_expected": 0, "features_actual": 0, "features_found": 0,
             "levels_ok": 0, "texts_ok": 0, "problems": []}
    problems = score["problems"]

    for exp_sub in expected["subclasses"]:
        score["subclasses"] += 1 #how many subclasses should be there
        match = next((s for s in actual["subclasses"] if names_match(s["name"], exp_sub["name"])),
                     None)
        if match is None:
            problems.append(f"subclass missing: {exp_sub['name']}")
            score["features_expected"] += len(exp_sub["features"])
            continue
        score["subclasses_found"] += 1 #you wouldn't believe it
        if match.get("class") == exp_sub.get("class"):
            score["class_ok"] += 1
        else:
            problems.append(f"{exp_sub['name']}: class {match.get('class')!r}, "
                            f"expected {exp_sub.get('class')!r}")
        if text_starts_with(match["description"], exp_sub.get("description_starts_with", "")):
            score["description_ok"] += 1
        else:
            problems.append(f"{exp_sub['name']}: description starts "
                            f"{match['description'][:60]!r}")

        score["features_expected"] += len(exp_sub["features"])
        score["features_actual"] += len(match["features"])
        for exp_feat in exp_sub["features"]:
            feat = next((f for f in match["features"] if names_match(f["name"], exp_feat["name"])),
                        None)
            if feat is None:
                problems.append(f"{exp_sub['name']}: feature missing: {exp_feat['name']}")
                continue
            score["features_found"] += 1
            if feat["level"] == exp_feat["level"]:  #TODO: check this
                score["levels_ok"] += 1
            else:
                problems.append(f"{exp_feat['name']}: level {feat['level']}, "
                                f"expected {exp_feat['level']}")
            if text_starts_with(feat["description"], exp_feat.get("description_starts_with", "")):
                score["texts_ok"] += 1
            else:
                problems.append(f"{exp_feat['name']}: text starts {feat['description'][:60]!r}")
        for feat in match["features"]:
            if not any(names_match(feat["name"], e["name"]) for e in exp_sub["features"]):
                problems.append(f"{exp_sub['name']}: unexpected feature: {feat['name']}")
    return score


def run_check(output_dir: Path = config.OUTPUT_DIR,
              expected_dir: Path = config.EXPECTED_DIR) -> dict:
    """Score every expected file against the output file of the same name.

    Prints each document's status and problems, then the totals as percentages. A
    missing output file scores as an empty document.

    Returns:
        The counts of score_document(), summed over all documents ({} if there are no
        expected files).
    """
    expected_files = sorted(expected_dir.glob("*.json"))
    if not expected_files:
        print(f"No expected JSON files found in {expected_dir}")
        return {}

    totals: dict = {}
    for expected_path in expected_files:
        output_path = output_dir / expected_path.name
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        if not output_path.exists():
            print(f"[MISSING ] {expected_path.stem}: no output (run `dnd2json convert` first)")
            score = score_document({"subclasses": []}, expected)
        else:
            actual = json.loads(output_path.read_text(encoding="utf-8"))
            score = score_document(actual, expected)
            status = "OK" if not score["problems"] else "DIFF"
            print(f"[{status:8s}] {expected_path.stem}")
        for problem in score["problems"]:
            print(f"\t- {problem}")
        for key, value in score.items():
            if key != "problems":
                totals[key] = totals.get(key, 0) + value

    def ratio_pct(part, whole):
        return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"

    print("\nTotals over", len(expected_files), "documents")
    print("  subclasses found   ", ratio_pct(totals["subclasses_found"], totals["subclasses"]))
    print("  class correct      ", ratio_pct(totals["class_ok"], totals["subclasses_found"]))
    print("  description correct", ratio_pct(totals["description_ok"], totals["subclasses_found"]))
    print("  feature recall     ", ratio_pct(totals["features_found"], totals["features_expected"]))
    print("  feature precision  ", ratio_pct(totals["features_found"], totals["features_actual"]))
    print("  level correct      ", ratio_pct(totals["levels_ok"], totals["features_found"]))
    print("  feature text start ", ratio_pct(totals["texts_ok"], totals["features_found"]))
    return totals
