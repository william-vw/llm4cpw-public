"""Violated knowledge constraints per pathway and experiment condition, from the runs database.

A constraint is violated in a run if any of its parts fails (e.g. cap5_1 counts as cap5), in the LTL check
(ltl_conf) or the other checks (cnstr_conf). Names are matched to the constraints of the pathway in the ontology,
so that stroke2_a1 and stroke2_a2 are two constraints. Runs whose count differs from the one behind cpw_score are
reported. Runs are selected as in stat_tests.py.

Tables:
  - per pathway and condition: runs, total violations over the runs, average (and SD) per run
  - per condition, over all pathways: the same
  - per constraint and condition: total violations (= runs that violate it) and average per run; every constraint
    of the ontology is listed. Printed (and saved) as "total (average)"; the CSV ..._long.csv has one row per
    constraint and condition, with numeric columns

Usage: python violations.py [--db out/results_db.sqlite] [--out-dir res/violations]
"""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd
from rdflib import Graph, Namespace, RDF, RDFS

HERE = Path(__file__).parent
ONTOLOGY = HERE / "data" / "prmt" / "knowledge" / "cnstrs" / "constraints.owl"
NS = Namespace("http://notation3.org/constraints.owl#")

# (incl_model_guide, incl_knowl, incl_vocab, optim_prmt) -> condition, in the order of the tables
CONDITIONS = {
    (0, 0, 0, 0): "baseline",
    (0, 0, 1, 0): "baseline + vocabulary",
    (1, 0, 0, 0): "+ guidelines",
    (1, 0, 1, 0): "+ guidelines + vocabulary",
    (0, 1, 0, 0): "+ constraints",
    (0, 1, 0, 1): "+ constraints (optimised)",
    (1, 1, 0, 0): "+ guidelines & constraints",
    (1, 1, 0, 1): "+ guidelines & constraints (optimised)",
}


def ontology_constraints():
    """{pathway: {constraint name: type}} from the ontology."""
    g = Graph().parse(ONTOLOGY, format="turtle")
    name = lambda x: str(g.value(x, RDFS.label) or str(x).split("#")[-1])
    return {name(pm): {name(c): str(t).split("#")[-1] for c in g.objects(pm, NS.hasConstraint)
                       for t in g.objects(c, RDF.type) if str(t).startswith(str(NS))}
            for pm in g.subjects(RDF.type, NS.ProcessModel)}


def violated(constraints, *confs):
    """Violated constraints of a run, from conformance summaries such as "FAILED: cap1,cap5_1".
    `constraints` holds the names of the pathway's constraints."""
    names = set()
    for conf in confs:
        conf = (conf or "").strip()
        if conf.startswith("FAILED:"):
            names |= {n.strip() for n in conf[len("FAILED:"):].split(",") if n.strip()}
        elif conf != "SUCCESS":
            raise ValueError(f"unexpected conformance summary: {conf!r}")
    found = set()
    for n in names:
        match = n if n in constraints else n.rsplit("_", 1)[0]  # else a part of a constraint, e.g. cap5_1
        if match not in constraints:
            raise ValueError(f"unknown constraint {n!r}")
        found.add(match)
    return sorted(found)


def load_runs(db_path):
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        df = pd.read_sql("SELECT * FROM runs", conn)
    # the same run selection as analyze_runs.ipynb
    df = df[(df["flag"] == "v5") & (df["status"] == "ok")].copy()  # failed runs have no scores
    keys = df[["incl_model_guide", "incl_knowl", "incl_vocab", "optim_prmt"]].fillna(0).astype(int)
    df["condition"] = pd.Categorical([CONDITIONS[k] for k in keys.itertuples(index=False, name=None)],
                                     categories=list(CONDITIONS.values()), ordered=True)
    cnstrs = ontology_constraints()
    df["violated"] = [violated(cnstrs[c], a, b) for c, a, b in zip(df["cpw_name"], df["ltl_conf"], df["cnstr_conf"])]
    df["n_violated"] = df["violated"].str.len()
    return df


def differences(df):
    """Runs whose number of violations differs from the one behind cpw_score, per pathway and condition."""
    diff = df.assign(extra=df["n_violated"] - (df["cpw_total_cnstrs"] - df["cpw_succ_cnstrs"]))
    diff["score"] = 1 - diff["n_violated"] / diff["cpw_total_cnstrs"]
    table = diff.groupby(["cpw_name", "condition"], observed=True).agg(
        runs_differing=("extra", lambda e: int((e != 0).sum())), extra_violations=("extra", "sum"),
        cpw_score_stored=("cpw_score", "mean"), cpw_score_separate=("score", "mean"))
    return table[table["runs_differing"] > 0].reset_index()


def summarise(df, keys):
    table = df.groupby(keys, observed=True)["n_violated"].agg(runs="count", total="sum", mean="mean", sd="std")
    return table.reset_index()


def per_constraint(df):
    """One row per pathway, constraint and condition: runs, total violations over them, average per run.
    A constraint is violated at most once in a run."""
    cnstrs = ontology_constraints()
    rows = []
    for (cpw, condition), runs in df.groupby(["cpw_name", "condition"], observed=True):
        for name, kind in sorted(cnstrs[cpw].items()):
            total = sum(name in v for v in runs["violated"])
            rows.append({"cpw_name": cpw, "constraint": name, "type": kind, "condition": condition,
                         "runs": len(runs), "total": total, "average": total / len(runs)})
    return pd.DataFrame(rows)


def wide(long, conditions):
    """Constraints against conditions, with cells "total (average)"; "-" where a condition has no runs."""
    cells = long.assign(cell=[f"{t} ({a:.2f})" for t, a in zip(long["total"], long["average"])])
    table = cells.pivot(index=["cpw_name", "constraint", "type"], columns="condition", values="cell")
    return table.reindex(columns=conditions).fillna("-").rename_axis(columns=None).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=HERE / "out" / "results_db.sqlite", type=Path)
    ap.add_argument("--out-dir", type=Path, help="also write every table as a CSV file into this folder")
    args = ap.parse_args()

    df = load_runs(args.db)
    long = per_constraint(df)
    tables = {
        "per_pathway": ("Violations per pathway and condition", summarise(df, ["cpw_name", "condition"])),
        "per_condition": ("Violations per condition, all pathways", summarise(df, ["condition"])),
        "per_constraint": ("Violations per constraint and condition: total (average per run)",
                           wide(long, list(df["condition"].cat.categories))),
    }
    diff = differences(df)
    if len(diff):
        tables["vs_cpw_score"] = ("WARNING: counts differ from those behind cpw_score", diff)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        long.to_csv(args.out_dir / "violations_per_constraint_long.csv", index=False)
    for name, (title, table) in tables.items():
        print(f"\n{title}\n{table.to_string(index=False, float_format=lambda v: f'{v:.2f}')}")
        if args.out_dir:
            table.to_csv(args.out_dir / f"violations_{name}.csv", index=False)


if __name__ == "__main__":
    main()
