"""Command line: `dnd2json <command>` (or `python -m dnd2json.cli <command>`).

    dnd2json train                      train the block classifier on data/gold
    dnd2json convert --all              convert every PDF in media/eng/pdf
    dnd2json convert "path/to/x.pdf"    convert specific PDFs
    dnd2json check                      compare outputs with data/expected
    dnd2json extract                    only stage 1 (blocks CSVs), e.g. to pre-run OCR
    dnd2json evaluate [models...]       compare classifier models (step 3/4 harness)

Typical first run:  dnd2json train  ->  dnd2json convert --all  ->  dnd2json check

Each command is a thin wrapper: the work happens in the module named in its function.
Imports sit inside the functions so `dnd2json check` doesn't load scikit-learn etc.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from dnd2json import config
from dnd2json.errors import DnD2JsonError


def cmd_train(args) -> int:
    """`dnd2json train`: fit the block classifier on data/gold and save it."""
    from dnd2json.classifier.block_classifier import train_and_save
    meta = train_and_save()
    print(f"Trained on {meta['rows']} blocks {meta['label_counts']}")
    print(f"Saved to {config.MODEL_PATH}")
    return 0


def cmd_convert(args) -> int:
    """`dnd2json convert`: PDFs -> JSON. Exit code 1 if any PDF failed or crashed, 2 if
    there was nothing to convert."""
    from dnd2json.pipeline.convert import convert_many
    pdfs = _collect_pdf_paths(args)
    if not pdfs:
        print("Nothing to convert: give PDF paths or --all.")
        return 2
    report = convert_many(pdfs, Path(args.out), force_extract=args.force_extract,
                          debug=args.debug)
    counts = {status: sum(r["status"] == status for r in report)
              for status in ("ok", "warnings", "failed", "error")}
    print(f"\n{len(report)} PDFs: {counts['ok']} ok, {counts['warnings']} with warnings, "
          f"{counts['failed']} failed, {counts['error']} crashed (bugs)")
    print(f"JSON in {args.out}, run report in {Path(args.out) / '_report.json'}")
    return 1 if counts["failed"] or counts["error"] else 0


def cmd_check(args) -> int:
    """`dnd2json check`: score the JSON output against data/expected (always exits 0)."""
    from dnd2json.pipeline.check import run_check
    run_check(Path(args.out), Path(args.expected))
    return 0


def cmd_extract(args) -> int:
    """`dnd2json extract`: stage 1 only, into data/blocks.

    Text-layer PDFs are extracted in this process; scanned ones by extract.py running in
    the OCR environment (skipped, exit code 1, if it isn't set up or with --text-only).
    """
    from dnd2json.pipeline import extract
    common = ["--in", str(args.input), "--out", str(config.BLOCKS_DIR)]
    if args.force:
        common.append("--force")
    status = extract.main(common + ["--only", "text"])
    if args.text_only:
        return status
    if not config.OCR_PYTHON.exists():
        print(f"\nOCR environment not found ({config.OCR_PYTHON}): scanned PDFs skipped. "
              "See README, 'OCR setup'.")
        return status or 1
    ocr = subprocess.run([str(config.OCR_PYTHON), str(config.EXTRACT_SCRIPT), *common,
                          "--only", "ocr"])
    return status or ocr.returncode


def cmd_evaluate(args) -> int:
    """`dnd2json evaluate`: cross-validate the candidate classifier models."""
    from dnd2json.classifier import evaluate
    evaluate.main(args.models)
    return 0


def _collect_pdf_paths(args) -> list[Path]:
    """With --all: every *.pdf in --in, sorted. Otherwise the given paths that exist;
    missing ones are printed and skipped."""
    if args.all:
        return sorted(Path(args.input).glob("*.pdf"))
    missing = [p for p in args.pdfs if not Path(p).exists()]
    for path in missing:
        print(f"Not found: {path}")
    return [Path(p) for p in args.pdfs if Path(p).exists()]


def build_parser() -> argparse.ArgumentParser:
    """The argument parser: one subcommand per cmd_* function."""
    parser = argparse.ArgumentParser(prog="dnd2json", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("train", help="train the block classifier").set_defaults(func=cmd_train)

    convert = commands.add_parser("convert", help="PDF -> JSON")
    convert.add_argument("pdfs", nargs="*", help="PDF files to convert")
    convert.add_argument("--all", action="store_true", help="every PDF in --in")
    convert.add_argument("--in", dest="input", default=str(config.PDF_DIR))
    convert.add_argument("--out", default=str(config.OUTPUT_DIR))
    convert.add_argument("--force-extract", action="store_true",
                         help="redo stage 1 even if blocks CSVs are up to date")
    convert.add_argument("--debug", action="store_true",
                         help="also write <out>/debug/<name>.debug.csv: every block's role")
    convert.set_defaults(func=cmd_convert)

    check = commands.add_parser("check", help="compare outputs with expected JSON")
    check.add_argument("--out", default=str(config.OUTPUT_DIR))
    check.add_argument("--expected", default=str(config.EXPECTED_DIR))
    check.set_defaults(func=cmd_check)

    extract = commands.add_parser("extract", help="stage 1 only: PDFs -> blocks CSVs")
    extract.add_argument("--in", dest="input", default=str(config.PDF_DIR))
    extract.add_argument("--force", action="store_true",
                         help="redo PDFs even if their blocks CSV is up to date")
    extract.add_argument("--text-only", action="store_true", help="skip OCR PDFs")
    extract.set_defaults(func=cmd_extract)

    evaluate = commands.add_parser("evaluate", help="compare classifier models")
    evaluate.add_argument("models", nargs="*", help="model names (default: all)")
    evaluate.set_defaults(func=cmd_evaluate)
    return parser


def main(argv=None) -> int:
    """Run one command; returns its exit code (1 on a DnD2JsonError, 130 on Ctrl+C)."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except DnD2JsonError as e:  # expected problems: show the message, not a traceback
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
