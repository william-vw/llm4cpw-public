#!/usr/bin/env python3
# eval_aligner.py
"""
Evaluate the LLM activity aligner (step 2 of pipeline.py, libs/automatedActivityMapping.py)
against a human-annotated gold standard: precision, recall and F1.

Test set: one folder per case (default location: data/align_test/):

    data/align_test/<case>/
        source.bpmn      # LLM output process (set A)
        reference.bpmn   # reference process (set B)
        gold.csv         # human annotation, columns "Label from A","Best match in B"

Every label of set A needs a row in gold.csv; if no label of set B fits, leave the match empty (or write
"No match"). A gold.csv without a single entry is rejected as not annotated yet.
The "Labels in B" column is only there to help annotating: it is ignored when scoring, and its rows
are independent of the other two columns.
Matching is 1-1, as the aligner's prompt asks: a label of B can be used once, or as often as it
occurs if the reference process has several activities with that label.

Usage:

    # 1. create a case with a blank gold.csv (no API calls)
    python eval_aligner.py init cap-1 --source "out/<experiment>/<run>/process.bpmn" \\
        --reference data/ref/CAP.bpmn
    # 2. fill in "Best match in B" in data/align_test/cap-1/gold.csv by hand
    #    (the available labels are listed in its "Labels in B" column, and in labels_B.txt)
    # 3. run the aligner on all cases and score it
    python eval_aligner.py run -m gpt-5.6-low
    # re-score saved alignments without calling the LLM
    python eval_aligner.py score out/align_eval/<timestamp>

Scoring: a positive is a (label A, label B) pair.
    TP: predicted pair that is in the gold standard
    FP: predicted pair that is not in the gold standard
    FN: gold pair that was not predicted
A label of A matched to the wrong label of B therefore counts as both an FP and an FN.
"No match" is not a pair: it only matters through the FPs/FNs it causes.
Labels are compared ignoring case and differences in whitespace.

The 95% confidence intervals are percentile bootstrap intervals: whole reference processes are resampled
with replacement (all cases sharing a reference process stay together, as their labels are not
independent). They are rough with few processes, and collapse to a point if all processes score alike.
"""

import argparse
import collections
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DEFAULT_TEST_DIR = BASE / "data" / "align_test"
DEFAULT_MODEL = "gpt-5.6-low"   # "mapping_model" in batch_runner.py

COL_A, COL_B = "Label from A", "Best match in B"
COL_REF = "Labels in B"    # annotation aid in gold.csv; not used for scoring
NO_MATCH = "no match"


def norm(label) -> str:
    return " ".join(str(label).split()).casefold()


def aligner_module(needs_api: bool):
    """Import the aligner; it builds its OpenAI client on import, which requires a key."""
    if needs_api and not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")
    os.environ.setdefault("OPENAI_API_KEY", "unused")
    sys.path.insert(0, str(BASE))
    from libs import automatedActivityMapping
    return automatedActivityMapping


def read_alignment(path: Path) -> dict:
    """Read an alignment CSV as {normalised A label: (A label, B label)}."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, skipinitialspace=True)
    missing = {COL_A, COL_B} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
    rows = {}
    for a, b in zip(df[COL_A], df[COL_B]):
        if not a.strip() and not b.strip():
            continue    # rows that only continue the "Labels in B" column
        key = norm(a)
        if key in rows and norm(rows[key][1]) != norm(b):
            raise ValueError(f"{path}: conflicting rows for label {a!r}")
        rows[key] = (a, b)
    return rows


def load_gold(case: Path, aligner) -> dict:
    """Read gold.csv and check it against the labels in the two models."""
    path = case / "gold.csv"
    gold = read_alignment(path)
    labels_a = {norm(x): x for x in aligner.extract_activity_names(case / "source.bpmn")}
    labels_b = collections.Counter(
        norm(x) for x in aligner.extract_activity_names(case / "reference.bpmn"))

    problems = []
    problems += [f"no row for label of A: {labels_a[k]!r}" for k in labels_a.keys() - gold.keys()]
    problems += [f"not a label of A: {gold[k][0]!r}" for k in gold.keys() - labels_a.keys()]
    blank = sum(not b.strip() for _, b in gold.values())
    if gold and blank == len(gold):
        problems.append("not annotated yet: every match is empty")
    for a, b in gold.values():
        if norm(b) not in ("", NO_MATCH) and norm(b) not in labels_b:
            problems.append(f"not a label of B: {b!r} (row {a!r})")
    used = collections.Counter(norm(b) for _, b in gold.values())
    for b, n in used.items():
        if b in labels_b and n > labels_b[b]:
            rows = ", ".join(repr(a) for a, x in gold.values() if norm(x) == b)
            problems.append(f"not 1-1: {b!r} is used {n} times but occurs {labels_b[b]} time(s) "
                            f"in B (rows {rows})")
    if problems:
        raise ValueError(f"{path}:\n  " + "\n  ".join(sorted(problems)))
    if blank:   # make a half-finished annotation visible
        print(f"{case.name}: {blank} of {len(gold)} labels have an empty match, counted as 'No match'.")
    return gold


def pairs(alignment: dict) -> set:
    return {(a, norm(b)) for a, (_, b) in alignment.items() if norm(b) not in ("", NO_MATCH)}


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def score_case(gold: dict, pred: dict) -> dict:
    g, p = pairs(gold), pairs(pred)
    result = prf(len(g & p), len(p - g), len(g - p))
    result["labels"] = len(gold)
    result["errors"] = [
        {"label": (gold.get(a) or pred[a])[0],
         "gold": (gold[a][1] or "No match") if a in gold else "(not a label of A)",
         "predicted": (pred[a][1] or "No match") if a in pred else "(missing)"}
        for a in sorted({a for a, _ in g ^ p})
    ]
    return result


def bootstrap_ci(groups: list, samples: int, seed: int = 0) -> dict:
    """95% intervals of the micro and macro scores; `groups` holds one list of case results per process."""
    keys = ("tp", "fp", "fn", "precision", "recall", "f1")
    sums = np.array([[sum(r[k] for r in g) for k in keys] + [len(g)] for g in groups], dtype=float)
    drawn = np.random.default_rng(seed).integers(0, len(groups), (samples, len(groups)))
    tp, fp, fn, p, r, f, n = sums[drawn].sum(axis=1).T

    def ratio(num, den):
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)

    scores = {
        "micro": {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
                  "f1": ratio(2 * tp, 2 * tp + fp + fn)},
        "macro": {"precision": p / n, "recall": r / n, "f1": f / n},
    }
    return {avg: {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in m.items()}
            for avg, m in scores.items()}


def report(results: dict, failed: dict, out_dir: Path, meta: dict, processes: dict, samples: int):
    width = max([len(c) for c in results] + [len("macro average")])
    row = "{:<%d}  {:>6} {:>4} {:>4} {:>4}  {:>9} {:>6} {:>6}" % width

    print("\n" + row.format("case", "labels", "TP", "FP", "FN", "precision", "recall", "F1"))
    for case, r in results.items():
        print(row.format(case, r["labels"], r["tp"], r["fp"], r["fn"],
                         f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}"))

    summary = dict(meta, cases=results, failed=failed)
    if results:
        micro = prf(*(sum(r[k] for r in results.values()) for k in ("tp", "fp", "fn")))
        macro = {k: sum(r[k] for r in results.values()) / len(results)
                 for k in ("precision", "recall", "f1")}
        labels = sum(r["labels"] for r in results.values())
        summary.update(labels=labels, micro=micro, macro=macro)
        print(row.format("micro average", labels, micro["tp"], micro["fp"], micro["fn"],
                         *(f"{micro[k]:.3f}" for k in ("precision", "recall", "f1"))))
        print(row.format("macro average", "", "", "", "",
                         *(f"{macro[k]:.3f}" for k in ("precision", "recall", "f1"))))

        groups = {}
        for case, r in results.items():
            groups.setdefault(processes[case], []).append(r)
        if samples > 0 and len(groups) > 1:
            ci = bootstrap_ci(list(groups.values()), samples)
            summary["ci95"] = dict(ci, processes=len(groups), bootstrap_samples=samples)
            print(f"\n95% confidence intervals ({len(groups)} reference processes, {samples} bootstrap samples):")
            for avg, metrics in ci.items():
                print(f"  {avg}: " + ", ".join(f"{k} {lo:.3f}-{hi:.3f}" for k, (lo, hi) in metrics.items()))
            if len(groups) < 10:
                print("  Rough estimate: fewer than 10 reference processes.")
        elif samples > 0:
            print("\nNo confidence intervals: they need at least 2 different reference processes.")

        print(f"\nScored: {labels} labels in {len(results)} case(s), "
              f"{micro['tp'] + micro['fn']} gold matches, {micro['tp'] + micro['fp']} predicted matches.")

        for case, r in results.items():
            for e in r["errors"]:
                print(f"\n[{case}] {e['label']}\n    gold:      {e['gold']}\n    predicted: {e['predicted']}")

    if failed:
        print(f"\n{len(failed)} case(s) NOT included in the scores:")
        for case, error in failed.items():
            print(f"  {case}: {error}")

    out_path = out_dir / "scores.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved: {out_path}")


def write_labels_b(path: Path, labels: list):
    """List the reference labels for the annotator, one line per activity."""
    path.write_text("\n".join(sorted(" ".join(x.split()) for x in labels)) + "\n")


def gold_table(labels_a: list, matches: list, labels_b: list) -> pd.DataFrame:
    """gold.csv: one row per label of A, plus a column listing the labels of B (one per activity).
    The shorter of the two is padded with empty cells."""
    listed = sorted(" ".join(x.split()) for x in labels_b)
    size = max(len(labels_a), len(listed))
    columns = {COL_A: labels_a, COL_B: matches, COL_REF: listed}
    return pd.DataFrame({name: list(v) + [""] * (size - len(v)) for name, v in columns.items()})


def cmd_init(args):
    aligner = aligner_module(needs_api=False)
    case = args.test_dir / args.case
    if case.exists():
        sys.exit(f"{case} already exists; not overwriting it.")
    labels_a = aligner.extract_activity_names(args.source)
    labels_b = aligner.extract_activity_names(args.reference)

    case.mkdir(parents=True)
    shutil.copy(args.source, case / "source.bpmn")
    shutil.copy(args.reference, case / "reference.bpmn")
    unique_a = list(dict.fromkeys(" ".join(x.split()) for x in labels_a))
    gold_table(unique_a, [""] * len(unique_a), labels_b).to_csv(case / "gold.csv", index=False)
    write_labels_b(case / "labels_B.txt", labels_b)
    print(f"Created {case}\nNow fill in '{COL_B}' in {case / 'gold.csv'} "
          f"(a label listed under '{COL_REF}'; leave empty if none fits).")


def evaluate(args, out_dir: Path, predict, meta: dict, aligner, available: set | None = None) -> bool:
    """Score every case; `predict(case)` returns the path of the predicted alignment CSV.
    If `available` is given, other cases are skipped. Returns False if a case could not be scored."""
    cases = sorted(p.parent for p in args.test_dir.glob("*/gold.csv"))
    if args.cases:
        wanted = set(args.cases.split(","))
        unknown = wanted - {c.name for c in cases}
        if unknown:
            sys.exit(f"Unknown case(s): {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c.name in wanted]
    if available is not None and cases:
        skipped = [c.name for c in cases if c.name not in available]
        if skipped:
            print(f"Not in this results folder, skipped: {', '.join(skipped)}")
        cases = [c for c in cases if c.name in available]
        if not cases:
            print("None of the selected cases is in this results folder.")
            return True
    if not cases:
        sys.exit(f"No cases in {args.test_dir}; create one with 'eval_aligner.py init'.")

    # validate the whole gold standard before spending anything on LLM calls
    golds, invalid = {}, []
    for case in cases:
        try:
            golds[case] = load_gold(case, aligner)
        except (OSError, ValueError, RuntimeError) as e:
            invalid.append(str(e))
    if invalid:
        sys.exit("Invalid gold standard:\n" + "\n".join(invalid))

    results, failed = {}, {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for case, gold in golds.items():
        try:
            results[case.name] = score_case(gold, read_alignment(predict(case)))
        except Exception as e:  # one bad LLM response must not lose the other cases
            failed[case.name] = f"{type(e).__name__}: {e}"
    processes = {c.name: (c / "reference.bpmn").read_bytes() for c in golds}
    report(results, failed, out_dir, meta, processes, args.bootstrap)
    return not failed


def cmd_run(args):
    aligner = aligner_module(needs_api=True)
    out_dir = args.out_dir or BASE / "out" / "align_eval" / datetime.now().strftime("%Y%m%d_%H%M%S")
    usage = []

    def predict(case: Path) -> Path:
        print(f"Aligning {case.name} [{args.model}] ...", flush=True)
        folder = out_dir / case.name
        folder.mkdir(parents=True, exist_ok=True)
        pred = folder / "label_align.csv"
        pred.unlink(missing_ok=True)    # never score a previous run's alignment
        aligner.align(str(case / "source.bpmn"), str(case / "reference.bpmn"),
                      str(folder / "mapped.bpmn"), model=args.model, print_map=True, usage_log=usage)
        return pred

    if not evaluate(args, out_dir, predict, {"model": args.model, "usage": usage}, aligner):
        sys.exit(1)


def cmd_score(args):
    pred_dir = args.predictions
    available = {p.parent.name for p in pred_dir.glob("*/label_align.csv")}
    if not available:
        sys.exit(f"{pred_dir} is not a results folder of the label aligner: no <case>/label_align.csv in it. "
                 "Give the folder written by 'eval_aligner.py run', e.g. out/align_eval/<timestamp>.")
    aligner = aligner_module(needs_api=False)
    if not evaluate(args, args.out_dir or pred_dir,
                    lambda case: pred_dir / case.name / "label_align.csv",
                    {"predictions": str(pred_dir)}, aligner, available):
        sys.exit(1)


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR,
                        help="Folder with the test cases (default: data/align_test).")

    p = argparse.ArgumentParser(description="Evaluate the LLM activity aligner against a gold standard.")
    sub = p.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", parents=[common], help="Create a test case with a blank gold.csv.")
    init.add_argument("case", help="Name of the new case, e.g. cap-1.")
    init.add_argument("--source", type=Path, required=True, help="BPMN file of the LLM output process.")
    init.add_argument("--reference", type=Path, required=True, help="BPMN file of the reference process.")
    init.set_defaults(func=cmd_init)

    run = sub.add_parser("run", parents=[common], help="Run the aligner on the test cases and score it.")
    run.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"Alignment model (default: {DEFAULT_MODEL}).")
    run.set_defaults(func=cmd_run)

    score = sub.add_parser("score", parents=[common], help="Score saved alignments (no LLM calls).")
    score.add_argument("predictions", type=Path,
                       help="Results folder of the label aligner (written by 'run'): <case>/label_align.csv.")
    score.set_defaults(func=cmd_score)

    for s in (run, score):
        s.add_argument("--cases", help="Comma-separated subset of case names.")
        s.add_argument("--bootstrap", type=int, default=10_000, metavar="N",
                       help="Bootstrap samples for the confidence intervals; 0 to skip (default: 10000).")
        s.add_argument("--out-dir", type=Path, help="Where to write the results.")

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
