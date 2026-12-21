#!/usr/bin/env python3
"""
Compute structural similarity + constraint satisfaction (incl. vacuity). 

As a library, this holds the scoring of pipeline.py (Step 4 and Step 5/5b): compute_struct and compute_constraints
(which raise ScoringError, carrying the run status, when a step fails).

As a script, it recomputes the scores of existing runs and updates the results database. For every run folder
(out/<experiment>/Run-*/) that has a row in the results db (matched on the run's mapped BPMN path), it runs the
same calculations as pipeline.py:

  - structural similarity  -> node_sim, struct_sim, ged, struct_sim_seconds
  - LTL constraints        -> ltl_score, ltl_conf, ltl_seconds
  - vacuity of LTL constraints -> ltl_vacuous, ltl_vacuous_parts, ltl_score_nonvac (see "Vacuity" below)
  - other constraints      -> cnstr_score, cnstr_conf, cnstr_seconds
  - overall constraint score -> cpw_succ_cnstrs, cpw_total_cnstrs, cpw_score

The reference model / constraint files are chosen as batch_runner.py + pipeline.py
choose them (<cpw>.bpmn).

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

Vacuity: constraints that are implications hold vacuously when their trigger never occurs. What triggers each
constraint is taken from the constraints ontology (its class and properties: the preceding task of an optional
dependency, the interfered task of a conflict, the condition marker of a conditional, the first alternative of a
pair), not from the LTL formulas. For every constraint whose LTL checks all hold, LoLA checks for each
implication part that its trigger task never occurs on the model. `ltl_vacuous` lists the constraints that hold
only vacuously (all parts are implications, all triggers never fire). `ltl_vacuous_parts` lists the vacuous
implication parts (`<name>#<i>`), also inside constraints with assertive parts (Heart Failure's
`F a AND G (F b -> ...)`: `hf2#2` if b never occurs). Entry/exit points, `NOT b U a` orders and PartOf are
never vacuous; hand-written LtlConstraints are not covered. `ltl_score_nonvac` is the fraction of LTL constraints
that hold non-vacuously. ltl_score, ltl_conf and cpw_score are unchanged. Disable with --no-vacuity. (The
columns are added to the db if missing.)

Note: when run as a script, it re-executes itself with PYTHONHASHSEED=0 (struct. similarity is otherwise not
reproducible).

Usage:
  python compute_scores.py                       # all run folders in out/
  python compute_scores.py --dry-run             # show what would be done
  python compute_scores.py --only "stroke 4"     # folders whose name contains text
  python compute_scores.py --only "stroke 4,cap" # ... or any of several comma-separated texts
  python compute_scores.py --only-step struct    # struct | cnstr | both (default)
  python compute_scores.py --render              # also re-render cmp_ref/cmp_out.svg
  python compute_scores.py --target ref          # constraint compliance of the reference models
  python compute_scores.py --target ref --only cap --json-out ref_scores.json
  python compute_scores.py --target ref --ref-dir some/folder   # reference models in another folder
  python compute_scores.py --cpw "Stroke 4"                     # one reference model, by CPW name
  python compute_scores.py --bpmn my_model.bpmn --cpw "Stroke 4"  # one explicit file, against that CPW
  python compute_scores.py --bpmn my_model.bpmn --cpw "Stroke 4" --only-step cnstr --json-out scores.json
"""

import argparse
import importlib.util
import json
import os
import shutil
import sqlite3
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if __name__ == "__main__":
    # Structural similarity depends on Python's per-process string-hash seed (set iteration order
    # changes tie-breaking in the mapping / GED), so the score varies between processes. Re-launch
    # with a fixed seed so results are reproducible. Override with PYTHONHASHSEED=<n> in the environment.
    if "PYTHONHASHSEED" not in os.environ:
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    os.chdir(HERE)  # data/... paths are relative to this directory, as in pipeline.py

from rdflib import Graph, Literal, Namespace, RDF, RDFS  # noqa: E402
from libs.cmp4proc.bpmn_comparison.struct_simil import calculate_similarity as calc_struct_simil  # noqa: E402
from libs.cmp4proc.bpmn_highlighter import render_diff  # noqa: E402
from reduce_model import REDUCE_CPW, experiment_reduced_model  # noqa: E402
from libs.cmp4proc.ltl.lola.ltl_check import (  # noqa: E402
    check_constraints as check_ltl_cnstrs, run_lola, substitute_activities)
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


def label_of(name: str, labels) -> str:
    """The constraint (one of `labels`) that the check result `name` belongs to: the constraint itself
    (e.g. stroke2_a1, copd_p1), or one of its formulas (e.g. cap5_1 of cap5)."""
    return name if name in labels else label_cat(name)


def key_of(path: str) -> str:
    """Last three path parts: <experiment>/<Run-...>/<file>. Absolute prefixes differ between machines/moves."""
    return "/".join(Path(path).parts[-3:])


def reference_for(cpw: str) -> Path:
    """Same choice as batch_runner.py (gold file: <cpw>.bpmn)."""
    return REF_DIR / f"{cpw}.bpmn"


def parse_reference(ref: Path):
    """(cpw name, LTL constraint file) for a reference model file: the model is named after the CPW; a variant
    `<cpw>-or` has its own LTL file (<cpw>-or.json) but is checked against the constraints of <cpw>."""
    stem = ref.stem
    cpw = stem[:-len("-or")] if stem.endswith("-or") else stem
    ltl_path = CNSTR_DIR / f"{stem}.json"
    return cpw, ltl_path if ltl_path.exists() else CNSTR_DIR / f"{cpw}.json"


class ScoringError(Exception):
    """A scoring step failed. `status` is the run status for that step, as pipeline.py stores it in the db."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def compute_struct(ref: Path, bpmn: Path, render: bool = True, log=print, simil_matrix_folder=None):
    """Structural similarity of `bpmn` to the reference model `ref` (pipeline Step 4): node_sim, struct_sim, ged,
    struct_sim_seconds; with `render`, also cmp_ref.svg / cmp_out.svg are written next to `bpmn`
    (render_diff_seconds). Raises ScoringError("failed_calc_simil"). `log` receives the progress messages."""
    t0 = time.time()
    try:
        (node_sim, struct_sim, ged, diff), _ = calc_struct_simil(str(ref), str(bpmn), **{
            "verbose": False,
            "all_equiv_gw_evt_mappings": False,
            "incl_gw_dir": True,
            "simil_matrix_folder": simil_matrix_folder,
        })[0]
    except Exception as e:
        raise ScoringError("failed_calc_simil", str(e)) from e
    out = {"node_sim": node_sim, "struct_sim": struct_sim, "ged": ged, "struct_sim_seconds": round(time.time() - t0, 2)}
    log(f"→ Structural similarity: {struct_sim}")
    if render:
        folder = bpmn.parent
        t0 = time.time()
        try:
            render_diff(str(ref), str(bpmn), diff, backend="pm4py", show_output=False,
                        diag1_out=str(folder / "cmp_ref.svg"), diag2_out=str(folder / "cmp_out.svg"))
        except Exception as e:
            raise ScoringError("failed_calc_simil", str(e)) from e
        out["render_diff_seconds"] = round(time.time() - t0, 2)
    return out

# ---------------------------------------------------------------------------------------------------------------
# Vacuity of LTL constraints (triggers taken from the ontology)
# ---------------------------------------------------------------------------------------------------------------

CHECK_VACUITY = True
VACUITY_COLUMNS = (("ltl_vacuous", "TEXT"), ("ltl_vacuous_parts", "TEXT"), ("ltl_score_nonvac", "REAL"))


@lru_cache(maxsize=None)
def _convert_constraints_module():
    """data/prmt/knowledge/cnstrs/convert_constraints.py, which knows how the constraint classes map to formulas."""
    spec = importlib.util.spec_from_file_location("convert_constraints", CNSTR_DIR / "convert_constraints.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _vacuity_parts_of(c, types, g, cc):
    """The implication parts of constraint `c` (rdf:types `types`), one entry per top-level conjunct / formula
    that the ontology gives it, in order: the label of the task whose occurrence triggers the implication, or None
    for a part that asserts something (never vacuous). None if the constraint has no such parts to speak of
    (PartOf, LtlConstraint: a hand-written formula that the ontology does not describe).

    Per class (the formula shapes of cc._constraint_specs):
      TaskDependency: [`F dependent` if the dependent task is mandatory,] then the order
          constraint: triggered by the preceding task if that is optional, else assertive (`NOT B U A`);
      Conflict: triggered by the interfered task;
      Conditional / PrioritizedConditional: marker -> conditional task, and, with a preceding task, marker ->
          preceding task (right before): both triggered by the condition marker;
      Alternative: one part per pair of alternatives, triggered by the first one;
      EntryPoint / ExitPoint: assertive."""
    def task(prop):
        value = g.value(c, prop)
        return str(value) if isinstance(value, Literal) else cc._label(value, g, quote=False)

    if _CNSTR_NS.TaskDependency in types:
        primary, optional, mandatory = cc._dependency_properties(c, types, g)
        return ([None] if mandatory else []) + [task(primary) if optional else None]
    if _CNSTR_NS.Conflict in types:
        return [task(_CNSTR_NS.hasInterferedTask)]
    if _CNSTR_NS.EntryPoint in types or _CNSTR_NS.ExitPoint in types:
        return [None]
    if _CNSTR_NS.Conditional in cc._with_superclasses(types, g):
        marker = task(_CNSTR_NS.hasConditionMarker)
        return [marker] + ([marker] if g.value(c, _CNSTR_NS.hasPrecedingTask) is not None else [])
    if _CNSTR_NS.Alternative in types:
        alts = sorted(g.objects(c, _CNSTR_NS.hasAlternative), key=cc._natural_key)
        return [str(a1) if isinstance(a1, Literal) else cc._label(a1, g, quote=False)
                for i, a1 in enumerate(alts) for _ in alts[i + 1:]]
    return None


def ontology_vacuity_parts(ontology, cpw):
    """{constraint label: its implication parts (see _vacuity_parts_of)} for the constraints of `cpw` in the
    ontology. The label is the one load_constraint_map returns, i.e. what label_of gives for the names in the LTL file."""
    cc = _convert_constraints_module()
    g = cc.load_ontology(Path(ontology))
    out = {}
    for c in cc._model_constraints(cpw, g):
        label = g.value(c, RDFS.label)
        label = str(label) if label is not None else str(c).rsplit("#", 1)[-1]
        parts = _vacuity_parts_of(c, set(g.objects(c, RDF.type)), g, cc)
        if parts:
            out[label] = parts
    return out


def ontology_guards(ontology, cpw):
    """{constraint label: (guard marker task, onGuard)} for the guarded constraints of `cpw` in the ontology. A guarded
    constraint only applies to executions on which the marker occurs (onGuard) or does not occur (not onGuard)."""
    cc = _convert_constraints_module()
    g = cc.load_ontology(Path(ontology))
    out = {}
    for c in cc._model_constraints(cpw, g):
        guard = cc._guard(c, g)  # (quoted marker label, quoted condition label, onGuard) or None
        if guard is not None:
            label = g.value(c, RDFS.label)
            label = str(label) if label is not None else str(c).rsplit("#", 1)[-1]
            out[label] = (guard[0].strip('"'), guard[2])
    return out


def check_vacuity(ltl_res, ontology, cpw):
    """(labels of the constraints in `ltl_res` that hold only vacuously, their vacuous implication parts).

    The triggers come from the ontology (ontology_vacuity_parts), not from the LTL formulas. For each constraint
    of the ontology that holds (all its LTL results do), LoLA checks for each implication part that its trigger task
    never occurs (`G NOT task`) on the model that was checked. A part is named `<constraint>#<i>` (i: its position,
    see _vacuity_parts_of), also in constraints with other, assertive parts (e.g. `F a AND G (F b -> ...)`: part 2
    is vacuous if b never occurs).

    A guard (ontology_guards) is an implication of its own around the whole constraint. It is vacuous if no execution
    of the model satisfies it: the marker never occurs (onGuard), or occurs on every execution (not onGuard). It is
    named `<constraint>#guard`. The guard is checked separately: the parts' triggers are checked on all executions,
    whether or not the guard holds on them.

    A constraint is vacuous iff its guard is vacuous, or all of its parts are implications and all are vacuous."""
    model = ltl_res.model  # the checked Petri net: activity label -> event place, and the end condition

    # Constraint labels (as in the ontology) that were checked, and those with at least one failing LTL result.
    # The LTL results are named per constraint or per formula (cap6_1, cap6_2 of cap6); see label_of.
    labels = load_constraint_map(ontology, cpw)
    checked = {label_of(r.name, labels) for r in ltl_res.results}
    failed = {label_of(r.name, labels) for r in ltl_res.filter_results(False)}

    def holds_on_model(formula):
        """Whether the LTL formula, about one quoted activity label, holds on all executions of the checked model.
        None if the label is not an activity of the model."""
        try:
            f = substitute_activities(model.activity_symbols, formula, model.end_condition)
        except ValueError:
            # substitute_activities rejects a label that is not an activity of the model
            return None
        holds, _witness, _log = run_lola(ltl_res.lola_path, f, "lola")  # (holds, witness path, stderr)
        return holds

    # task -> result of never(task); a task is the trigger of many parts (e.g. every pair of an Alternative
    # starts with the same task, a preceding task is shared by several dependencies), so each is checked once
    never_cache = {}

    def never(task):
        """Whether `task` can never occur on any execution of the model, i.e. a part triggered by it is vacuous.
        Asks LoLA to check `G NOT ("task")` on the net of the constraint check (ltl_res.lola_path): LoLA checks an
        LTL formula on all paths, so it holds iff the task's event place is never marked. The quoted label is
        translated to that event place by substitute_activities, as in the constraint formulas."""
        if task not in never_cache:
            # None: the task is not in the model at all, so it cannot occur (and the part is vacuous)
            never_cache[task] = holds_on_model(f'G NOT ("{task}")') is not False
        return never_cache[task]

    @lru_cache(maxsize=None)  # constraints share guards
    def guard_never(marker, on):
        """Whether no execution of the model satisfies the guard on `marker`."""
        if on:
            return never(marker)
        # not onGuard: the guard holds on executions without the marker, so there is none iff every execution has it
        # (a marker that is not in the model never occurs, so the guard always holds)
        return holds_on_model(f'F ("{marker}")') is True

    vacuous, vacuous_parts = [], []
    all_parts, guards = ontology_vacuity_parts(ontology, cpw), ontology_guards(ontology, cpw)
    for label in [*all_parts, *(g for g in guards if g not in all_parts)]:
        parts = all_parts.get(label, [])
        # only a constraint that is satisfied can be satisfied vacuously: skip the failed ones, and those that
        # the LTL check did not cover (no formulas for them in the LTL file)
        if label not in checked or label in failed:
            continue
        # one flag per part: True if it is an implication whose trigger task is not None (None marks an assertive
        # part, e.g. `F B` or `NOT B U A`, which a model cannot satisfy for free) and never occurs
        flags = [t is not None and never(t) for t in parts]
        vacuous_parts += [f"{label}#{i}" for i, v in enumerate(flags, 1) if v]
        guard_vacuous = label in guards and guard_never(*guards[label])
        if guard_vacuous:
            vacuous_parts.append(f"{label}#guard")
        # the whole constraint is vacuous if its guard is, or if every one of its parts is (an assertive part
        # makes the latter False; a constraint without parts is not vacuous on that account)
        if guard_vacuous or (flags and all(flags)):
            vacuous.append(label)
    return vacuous, vacuous_parts


def compute_constraints(bpmn: Path, cpw: str, ltl_path: Path, ontology: str, vacuity: bool = True, log=print):
    """Constraint conformance of `bpmn` to the constraints of the CPW `cpw` (pipeline Step 5 and 5b): the LTL
    constraints in the file `ltl_path` (ltl_score, ltl_conf, ltl_seconds), their vacuity if `vacuity`
    (ltl_vacuous, ltl_vacuous_parts, ltl_score_nonvac), the other constraints of the ontology file `ontology`
    (cnstr_score, cnstr_conf, cnstr_seconds) and the overall score (cpw_succ_cnstrs, cpw_total_cnstrs, cpw_score).
    Raises ScoringError (status failed_ltl_check / failed_vacuity_check / failed_cnstr_check / failed_cpw_score).
    `log` receives the progress messages."""
    out = {}

    # LTL constraints
    try:
        t0 = time.time()
        ltl_res = check_ltl_cnstrs(str(bpmn), str(ltl_path))
        # this is the fine-grained score; not per constraint category, but per individual constraint
        out.update(ltl_score=ltl_res.score(), ltl_conf=ltl_res.summary(), ltl_seconds=round(time.time() - t0, 2))
    except Exception as e:
        raise ScoringError("failed_ltl_check", str(e)) from e
    log(f"LTL time: {out['ltl_seconds']}s")
    log(f"→ LTL score: {out['ltl_score']}")
    log(f"→ LTL conformance: {out['ltl_conf']}")

    # vacuity of the LTL constraints that hold (needs the ontology; without one, the check of the other constraints
    # below fails with the proper error)
    if vacuity and ontology:
        try:
            vacuous, vacuous_parts = check_vacuity(ltl_res, ontology, cpw)
            n = len(ltl_res.results)
            out.update(ltl_vacuous=",".join(vacuous) or None, ltl_vacuous_parts=",".join(vacuous_parts) or None,
                       ltl_score_nonvac=(len(ltl_res.filter_results(True)) - len(vacuous)) / n if n else 1.0)
        except Exception as e:
            raise ScoringError("failed_vacuity_check", str(e)) from e
        log(f"→ LTL score without vacuous constraints: {out['ltl_score_nonvac']}")
        log(f"→ Vacuously satisfied: constraints [{out['ltl_vacuous'] or ''}], parts [{out['ltl_vacuous_parts'] or ''}]")

    # other constraints
    try:
        if not ontology:
            raise ValueError("no constraints ontology given (cnstr_ontology)")
        t0 = time.time()
        cnstr_res = check_activ_cnstrs(ontology, str(bpmn), cpw)
        out.update(cnstr_score=cnstr_res.score(), cnstr_conf=cnstr_res.summary(),
                   cnstr_seconds=round(time.time() - t0, 2))
    except Exception as e:
        raise ScoringError("failed_cnstr_check", str(e)) from e
    log(f"→ Constraints (other) score: {out['cnstr_score']}")
    log(f"→ Constraints (other) conformance: {out['cnstr_conf']}")

    # overall: the constraints of this CPW in the ontology, a category fails if any of its individuals does
    try:
        cpw_cnstrs = load_constraint_map(ontology, cpw)
        # e.g. for CAP: {"cap1": "TaskDependency", "cap2": "TaskDependency", "cap4": "Conflict",
        # "cap5": "EntryPoint", "cap6": "PrioritizedConditional"}
        total = len(cpw_cnstrs)
        failed = {label_of(r.name, cpw_cnstrs) for res in (ltl_res, cnstr_res) for r in res.filter_results(False)}
        succ = total - len(failed)  # (assume that `failed` is in cpw_cnstrs)
        out.update(cpw_succ_cnstrs=succ, cpw_total_cnstrs=total, cpw_score=succ / total if total else 1.0)
    except Exception as e:
        raise ScoringError("failed_cpw_score", str(e)) from e
    log(f"→ Overall: {out['cpw_succ_cnstrs']}/{out['cpw_total_cnstrs']} constraints hold (score {out['cpw_score']})")
    return out


def _quiet(msg):
    """Progress messages of the scoring functions are not printed when recomputing (the OK line has the scores)."""


def progress(index, total, label):
    """Print which check is starting, and when."""
    print(f"[{time.strftime('%H:%M:%S')}] ({index}/{total}) checking {label} ...", flush=True)


def format_scores(upd):
    return "  ".join(f"{c}={upd[c]:.4g}" for c in ("struct_sim", "ltl_score", "ltl_score_nonvac", "cnstr_score", "cpw_score") if c in upd) \
        + (f"  vacuous=[{upd['ltl_vacuous']}]" if upd.get("ltl_vacuous") else "") \
        + (f"  vacuous_parts=[{upd['ltl_vacuous_parts']}]" if upd.get("ltl_vacuous_parts") else "")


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
            upd = compute_constraints(ref, cpw, ltl_path, str(CNSTR_DIR / "constraints.owl"), CHECK_VACUITY, log=_quiet)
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
    ref = reference_for(cpw)
    if do_struct and not ref.exists():
        print(f"FAIL  {bpmn.name}: reference {ref} not found")
        return 1
    progress(1, 1, bpmn.name)
    upd = {}
    try:
        if do_struct:
            upd.update(compute_struct(ref, bpmn, render, log=_quiet))
        if do_cnstr:
            upd.update(compute_constraints(bpmn, cpw, ltl_path, str(CNSTR_DIR / "constraints.owl"), CHECK_VACUITY, log=_quiet))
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
    if do_cnstr and CHECK_VACUITY and not args.dry_run:
        existing = {r[1] for r in conn.execute("PRAGMA table_info(runs)")}
        for col, typ in VACUITY_COLUMNS:
            if col not in existing:
                conn.execute(f"ALTER TABLE runs ADD COLUMN {col} {typ}")
        conn.commit()
    rows = {}
    for row in conn.execute("SELECT id, cpw_name, mapped_bpmn, cnstr_ontology, ltl_cnstr FROM runs WHERE mapped_bpmn IS NOT NULL"):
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
        ref = reference_for(cpw)
        ltl_path = CNSTR_DIR / f"{cpw}.json"
        ontology = row["cnstr_ontology"] or str(CNSTR_DIR / "constraints.owl")
        if not ref.exists():
            print(f"FAIL  {label}: reference {ref} not found"); n_fail += 1; continue

        progress(i, len(runs), label)
        upd = {}
        try:
            if do_struct:
                upd.update(compute_struct(ref, bpmn, args.render, log=_quiet))
            if do_cnstr:
                cnstr_bpmn = bpmn
                if cpw == REDUCE_CPW:
                    # SPECIFIC TO OUR EXPERIMENT (as in pipeline.py, step 3b): for Stroke 4, the constraints are
                    # checked on the reduced model (re-created from the mapped model, so that it is up to date)
                    cnstr_bpmn, n_act, _ = experiment_reduced_model(bpmn)
                    print(f"      (our experiment) constraints checked on the reduced model "
                          f"({n_act} activities removed): {cnstr_bpmn}")
                upd.update(compute_constraints(cnstr_bpmn, cpw, ltl_path, ontology, CHECK_VACUITY, log=_quiet))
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
    global REF_DIR, CHECK_VACUITY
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
    ap.add_argument("--no-vacuity", action="store_true",
                    help="skip the vacuity check of the LTL constraints (ltl_vacuous, ltl_vacuous_parts, ltl_score_nonvac)")
    ap.add_argument("--json-out", default=None,
                    help="with --target ref, --cpw or --bpmn, also save the results to this JSON file")
    args = ap.parse_args()
    if args.bpmn and not args.cpw:
        ap.error("--bpmn needs --cpw")

    REF_DIR = Path(args.ref_dir)
    CHECK_VACUITY = not args.no_vacuity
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
