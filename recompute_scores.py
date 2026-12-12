#!/usr/bin/env python3
"""
Recompute structural similarity + constraint satisfaction for existing runs
and update the results database.

For every run folder (out/<experiment>/Run-*/) that has a row in the results db
(matched on the run's mapped BPMN path), this runs the same calculations as
pipeline.py (Step 4 and Step 5/5b):

  - structural similarity  -> node_sim, struct_sim, ged, struct_sim_seconds
  - LTL constraints        -> ltl_score, ltl_conf, ltl_seconds
  - other constraints      -> cnstr_score, cnstr_conf, cnstr_seconds
  - overall constraint score -> cpw_succ_cnstrs, cpw_total_cnstrs, cpw_score

The reference model / constraint files are chosen as batch_runner.py + pipeline.py
choose them (<cpw>.bpmn; with knowledge statements, <cpw>_reif.bpmn is preferred when present).

For the CPW "Stroke 4" the constraints of runs are checked on a reduced model (SPECIFIC TO OUR EXPERIMENT; the
same as in pipeline.py: see reduce_model.py), which is re-created next to the mapped model; the structural
similarity still compares the full mapped model. This does not apply to --target ref, --cpw and --bpmn.

With --target ref, the constraint compliance of the reference models in a folder (--ref-dir, default data/ref) is
checked instead (structural similarity is meaningless for them, so only the constraint steps run). The db is not
touched; the results are printed, and saved as JSON with --json-out.

A single model can be given instead, either by CPW name or by BPMN file (alternatives; neither touches the db):
  --cpw <name>             the reference model of that CPW (<ref-dir>/<name>.bpmn): its constraint compliance.
  --bpmn <file> --cpw <name>  an explicit BPMN file, checked as a run would be (structural similarity to the
                           reference model of that CPW + its constraints). --bpmn needs --cpw.

Note: re-executes itself with PYTHONHASHSEED=0 (struct. similarity is otherwise not reproducible).

Usage:
  python recompute_scores.py                       # all run folders in out/
  python recompute_scores.py --dry-run             # show what would be done
  python recompute_scores.py --only "stroke 4"     # folders whose name contains text
  python recompute_scores.py --only "stroke 4,cap" # ... or any of several comma-separated texts
  python recompute_scores.py --only-step struct    # struct | cnstr | both (default)
  python recompute_scores.py --render              # also re-render cmp_ref/cmp_out.svg
  python recompute_scores.py --target ref          # constraint compliance of the reference models
  python recompute_scores.py --target ref --only cap --json-out ref_scores.json
  python recompute_scores.py --target ref --ref-dir some/folder   # reference models in another folder
  python recompute_scores.py --cpw "Stroke 4"                     # one reference model, by CPW name
  python recompute_scores.py --bpmn my_model.bpmn --cpw "Stroke 4"  # one explicit file, against that CPW
  python recompute_scores.py --bpmn my_model.bpmn --cpw "Stroke 4" --only-step cnstr --json-out scores.json
"""

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
import traceback
from pathlib import Path

# Structural similarity depends on Python's per-process string-hash seed (set iteration order
# changes tie-breaking in the mapping / GED), so the score varies between processes. Re-launch
# with a fixed seed so results are reproducible. Override with PYTHONHASHSEED=<n> in the environment.
if "PYTHONHASHSEED" not in os.environ:
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])

HERE = Path(__file__).resolve().parent
os.chdir(HERE)  # data/... paths are relative to this directory, as in pipeline.py
sys.path.insert(0, str(HERE))

from rdflib import Graph, Literal, Namespace, RDF, RDFS  # noqa: E402
from libs.cmp4proc.bpmn_comparison.struct_simil import calculate_similarity as calc_struct_simil  # noqa: E402
from libs.cmp4proc.bpmn_highlighter import render_diff  # noqa: E402
from reduce_model import REDUCE_CPW, experiment_reduced_model  # noqa: E402
from libs.cmp4proc.ltl.lola.ltl_check import check_constraints as check_ltl_cnstrs  # noqa: E402
from libs.cmp4proc.activ_cnstr.activ_cnstr_check import check_constraints as check_activ_cnstrs  # noqa: E402

REF_DIR = Path("data/ref")
CNSTR_DIR = Path("data/prmt/knowledge/cnstrs")
MAPPED_NAME = "process_mapped_fixed_layout.bpmn"



_CNSTR_NS = Namespace("http://notation3.org/constraints.owl#")


def load_constraint_map(ontology_path: str, model_name: str):
    """{label: class name} of the constraints of `model_name` (copy of pipeline.load_constraint_map;
    importing pipeline would require OPENAI_API_KEY)."""
    g = Graph()
    g.parse(str(ontology_path), format="turtle")
    candidates = list(g.subjects(RDFS.label, Literal(model_name))) + [_CNSTR_NS[model_name.replace(" ", "_")]]
    model = next((m for m in candidates if (m, RDF.type, _CNSTR_NS.ProcessModel) in g), None)
    if model is None:
        raise KeyError(f"No process model named {model_name!r} in the ontology")
    label_to_class = {}
    for c in set(g.objects(model, _CNSTR_NS.hasConstraint)):
        label = g.value(c, RDFS.label)
        label = str(label) if label is not None else str(c).rsplit("#", 1)[-1]
        classes = [str(t).rsplit("#", 1)[-1] for t in g.objects(c, RDF.type)
                   if str(t).startswith(str(_CNSTR_NS)) and t != _CNSTR_NS.ProcessModel]
        label_to_class[label] = classes[0]
    return label_to_class


def label_cat(name: str) -> str:
    """Constraint category from label: drop the part after the last underscore."""
    return name.rsplit("_", 1)[0] if "_" in name else name


def key_of(path: str) -> str:
    """Last three path parts: <experiment>/<Run-...>/<file>. Absolute prefixes differ between machines/moves."""
    return "/".join(Path(path).parts[-3:])


def reference_for(cpw: str, incl_knowl: bool) -> Path:
    """Same choice as batch_runner.py (gold file: <cpw>.bpmn) + pipeline.py Step 4 (reified variant)."""
    ref = REF_DIR / f"{cpw}.bpmn"
    if incl_knowl:
        reif = ref.with_name(ref.stem + "_reif.bpmn")
        if reif.exists():
            return reif
    return ref


def parse_reference(ref: Path):
    """(cpw name, LTL constraint file) for a reference model file: the model is named after the CPW; a variant
    `<cpw>-or` has its own LTL file (<cpw>-or.json) but is checked against the constraints of <cpw>."""
    stem = ref.stem
    cpw = stem[:-len("-or")] if stem.endswith("-or") else stem
    ltl_path = CNSTR_DIR / f"{stem}.json"
    return cpw, ltl_path if ltl_path.exists() else CNSTR_DIR / f"{cpw}.json"


def compute_struct(ref: Path, bpmn: Path, render: bool):
    t0 = time.time()
    (node_sim, struct_sim, ged, diff), _ = calc_struct_simil(str(ref), str(bpmn), **{
        "verbose": False,
        "all_equiv_gw_evt_mappings": False,
        "incl_gw_dir": True,
        "simil_matrix_folder": None,
    })[0]
    secs = round(time.time() - t0, 2)
    if render:
        folder = bpmn.parent
        render_diff(str(ref), str(bpmn), diff, backend="pm4py", show_output=False,
                    diag1_out=str(folder / "cmp_ref.svg"), diag2_out=str(folder / "cmp_out.svg"))
    return {"node_sim": node_sim, "struct_sim": struct_sim, "ged": ged, "struct_sim_seconds": secs}


def compute_constraints(bpmn: Path, cpw: str, ltl_path: Path, ontology: str):
    out = {}

    t0 = time.time()
    ltl_res = check_ltl_cnstrs(str(bpmn), str(ltl_path))
    out.update(ltl_score=ltl_res.score(), ltl_conf=ltl_res.summary(), ltl_seconds=round(time.time() - t0, 2))

    t0 = time.time()
    cnstr_res = check_activ_cnstrs(ontology, str(bpmn), cpw)
    out.update(cnstr_score=cnstr_res.score(), cnstr_conf=cnstr_res.summary(),
               cnstr_seconds=round(time.time() - t0, 2))

    cpw_cnstrs = load_constraint_map(ontology, cpw)
    total = len(cpw_cnstrs)
    failed = {label_cat(r.name) for res in (ltl_res, cnstr_res) for r in res.filter_results(False)}
    succ = total - len(failed)
    out.update(cpw_succ_cnstrs=succ, cpw_total_cnstrs=total, cpw_score=succ / total if total else 1.0)
    return out


def progress(index, total, label):
    """Print which check is starting, and when."""
    print(f"[{time.strftime('%H:%M:%S')}] ({index}/{total}) checking {label} ...", flush=True)


def format_scores(upd):
    return "  ".join(f"{c}={upd[c]:.4g}" for c in ("struct_sim", "ltl_score", "cnstr_score", "cpw_score") if c in upd)


def parse_only(text):
    """The lowercase, non-empty names of a comma-separated --only value (None: no filter)."""
    names = [n.strip().lower() for n in text.split(",") if n.strip()] if text else []
    return names or None


def matches(name, only):
    """Whether `name` contains any of the (lowercase) texts in `only`; everything matches without a filter."""
    return not only or any(n in name.lower() for n in only)


def recompute_reference_models(only, do_cnstr, out_path):
    """--target ref: check the constraint compliance of every reference model (data/ref/*.bpmn); results are
    printed (and written as JSON to `out_path`, if given), not stored in the db. Returns the number of failures."""
    refs = sorted(p for p in REF_DIR.glob("*.bpmn") if matches(p.stem, only))
    print(f"{len(refs)} reference models")
    if not do_cnstr:
        print("nothing to do: --only-step struct does not apply to reference models")
        return 0
    results, n_fail = {}, 0
    for i, ref in enumerate(refs, 1):
        progress(i, len(refs), ref.name)
        cpw, ltl_path = parse_reference(ref)
        try:
            upd = compute_constraints(ref, cpw, ltl_path, str(CNSTR_DIR / "constraints.owl"))
        except Exception as e:
            print(f"FAIL  {ref.name}: {e}")
            traceback.print_exc()
            n_fail += 1
            continue
        results[ref.stem] = upd
        print(f"OK    {ref.name}  " + format_scores(upd) + f"  ({upd['cpw_succ_cnstrs']}/{upd['cpw_total_cnstrs']})")
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False, default=str)
        print(f"saved to {out_path}")
    print(f"\ndone: {len(results)} checked, {n_fail} failed")
    return n_fail


def recompute_file(bpmn, cpw, do_struct, do_cnstr, render, out_path):
    """Check one BPMN file against the reference model and constraints of the CPW `cpw`. The results are printed
    (and written as JSON to `out_path`, if given); the db is not touched. Returns the number of failures."""
    bpmn = Path(bpmn)
    if not bpmn.is_file():
        print(f"FAIL  {bpmn}: file not found")
        return 1
    ltl_path = CNSTR_DIR / f"{cpw}.json"
    ref = reference_for(cpw, False)
    if do_struct and not ref.exists():
        print(f"FAIL  {bpmn.name}: reference {ref} not found")
        return 1
    progress(1, 1, bpmn.name)
    upd = {}
    try:
        if do_struct:
            upd.update(compute_struct(ref, bpmn, render))
        if do_cnstr:
            upd.update(compute_constraints(bpmn, cpw, ltl_path, str(CNSTR_DIR / "constraints.owl")))
    except Exception as e:
        print(f"FAIL  {bpmn.name}: {e}")
        traceback.print_exc()
        return 1
    print(f"OK    {bpmn.name}" + (f"  ref={ref.name}" if do_struct else "") + "  " + format_scores(upd)
          + (f"  ({upd['cpw_succ_cnstrs']}/{upd['cpw_total_cnstrs']})" if do_cnstr else ""))
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(upd, f, indent=4, ensure_ascii=False, default=str)
        print(f"saved to {out_path}")
    return 0


def find_runs(out_dir, only):
    """(experiment folders, run folders) of `out_dir`, limited to experiment folders matching `only`."""
    exp_dirs = [d for d in sorted(out_dir.iterdir()) if d.is_dir() and not d.name.startswith("prev")]
    if only:
        exp_dirs = [d for d in exp_dirs if matches(d.name, only)]
    return exp_dirs, [r for d in exp_dirs for r in sorted(d.glob("Run-*")) if r.is_dir()]


def recompute_runs(args, do_struct, do_cnstr):
    """--target runs: recompute the scores of the pipeline outputs and update the db. Returns the number of failures."""
    out_dir = Path(args.out_dir)
    db_path = Path(args.db) if args.db else out_dir / "results_db.sqlite"
    exp_dirs, runs = find_runs(out_dir, parse_only(args.only))
    print(f"{len(runs)} run folders in {len(exp_dirs)} experiment folders")

    conn = sqlite3.connect(db_path, timeout=30)
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.row_factory = sqlite3.Row
    rows = {}
    for row in conn.execute("SELECT id, cpw_name, incl_knowl, mapped_bpmn, cnstr_ontology, ltl_cnstr FROM runs WHERE mapped_bpmn IS NOT NULL"):
        rows[key_of(row["mapped_bpmn"])] = row

    n_ok = n_fail = n_skip = 0
    for i, run in enumerate(runs, 1):
        k = key_of(str(run / MAPPED_NAME))
        row = rows.get(k)
        label = f"{run.parent.name}/{run.name}"
        if row is None:
            print(f"SKIP  {label}: no db row with this mapped_bpmn"); n_skip += 1; continue
        bpmn = run / MAPPED_NAME
        if not bpmn.exists():
            print(f"SKIP  {label}: {MAPPED_NAME} not found"); n_skip += 1; continue

        cpw = row["cpw_name"]
        incl_knowl = bool(row["incl_knowl"])
        ref = reference_for(cpw, incl_knowl)
        ltl_path = CNSTR_DIR / f"{cpw}.json"
        ontology = row["cnstr_ontology"] or str(CNSTR_DIR / "constraints.owl")
        if not ref.exists():
            print(f"FAIL  {label}: reference {ref} not found"); n_fail += 1; continue

        progress(i, len(runs), label)
        upd = {}
        try:
            if do_struct:
                upd.update(compute_struct(ref, bpmn, args.render))
            if do_cnstr:
                cnstr_bpmn = bpmn
                if cpw == REDUCE_CPW:
                    # SPECIFIC TO OUR EXPERIMENT (as in pipeline.py, step 3b): for Stroke 4, the constraints are
                    # checked on the reduced model (re-created from the mapped model, so that it is up to date)
                    cnstr_bpmn, n_act, _ = experiment_reduced_model(bpmn)
                    print(f"      (our experiment) constraints checked on the reduced model "
                          f"({n_act} activities removed): {cnstr_bpmn}")
                upd.update(compute_constraints(cnstr_bpmn, cpw, ltl_path, ontology))
        except Exception as e:
            print(f"FAIL  {label}: {e}")
            traceback.print_exc()
            n_fail += 1
            continue  # leave the row untouched

        print(f"OK    {label}  ref={ref.name}  " + format_scores(upd))
        if not args.dry_run:
            sets = ", ".join(f"{c}=:{c}" for c in upd)
            conn.execute(f"UPDATE runs SET {sets} WHERE id=:id", {**upd, "id": row["id"]})
            conn.commit()
        n_ok += 1

    conn.close()
    print(f"\ndone: {n_ok} {'computed' if args.dry_run else 'updated'}, {n_fail} failed, {n_skip} skipped")
    return n_fail


def main():
    global REF_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=["runs", "ref"], default="runs",
                    help="runs: the pipeline outputs in --out-dir, updating the db (default); "
                         "ref: the reference models in data/ref (constraint compliance only, db untouched)")
    ap.add_argument("--out-dir", default="out", help="folder holding the experiment folders (default: out)")
    ap.add_argument("--db", default=None, help="results db (default: <out-dir>/results_db.sqlite)")
    ap.add_argument("--only", default=None, help="only experiment folders (runs) / reference models (ref) whose name contains this text "
                    "(case-insensitive); a comma-separated list matches any of its texts")
    ap.add_argument("--only-step", choices=["struct", "cnstr", "both"], default="both")
    ap.add_argument("--render", action="store_true", help="also re-render cmp_ref.svg / cmp_out.svg")
    ap.add_argument("--dry-run", action="store_true", help="compute and print, but do not write to the db")
    ap.add_argument("--ref-dir", default=str(REF_DIR),
                    help=f"folder of the reference models (default: {REF_DIR})")
    ap.add_argument("--cpw", default=None,
                    help="check one model instead (the db is not touched): the reference model of this CPW "
                         "(e.g. \"Stroke 4\"), or, with --bpmn, the CPW to check that file against")
    ap.add_argument("--bpmn", default=None,
                    help="check this one BPMN file against the CPW given with --cpw (the db is not touched)")
    ap.add_argument("--json-out", default=None,
                    help="with --target ref, --cpw or --bpmn, also save the results to this JSON file")
    args = ap.parse_args()
    if args.bpmn and not args.cpw:
        ap.error("--bpmn needs --cpw")

    REF_DIR = Path(args.ref_dir)
    do_struct = args.only_step in ("struct", "both")
    do_cnstr = args.only_step in ("cnstr", "both")
    if args.bpmn:
        n_fail = recompute_file(args.bpmn, args.cpw, do_struct, do_cnstr, args.render, args.json_out)
    elif args.cpw:
        # the reference model itself: only its constraints are of interest
        n_fail = recompute_file(REF_DIR / f"{args.cpw}.bpmn", args.cpw, False, do_cnstr, False, args.json_out)
    elif args.target == "ref":
        n_fail = recompute_reference_models(parse_only(args.only), do_cnstr, args.json_out)
    else:
        n_fail = recompute_runs(args, do_struct, do_cnstr)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
