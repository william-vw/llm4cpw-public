"""Statistical significance of the prompt-condition results, computed from the runs database.

Metrics: structural similarity (struct_sim) and knowledge constraint conformance (cpw_score).
Conditions: B = baseline, G = + modelling guidelines, K = + knowledge constraints,
GK = + guidelines & constraints. The unit of analysis is the pathway (mean over its runs).

Main analysis (unoptimised prompts):
  - G, K, GK vs B: two-sided paired t test, Holm-adjusted over the 3 comparisons, with
    mean difference, 95% CI (unadjusted) and Cohen's d_z
  - spread of the per-pathway gains over baseline
Additional analyses:
  - Friedman test with Kendall's W
  - exact Wilcoxon signed-rank tests (G, K, GK vs B; Holm over 3)
  - paired t tests over all 6 pairs (Holm over 6)
  - Welch's t and Cohen's d over the runs within each pathway (Holm over 36 per metric)
  - everything across pathways repeated with the manually optimised prompt (CAP)

With --vocab, only the effect of adding the constraint vocabulary (the task labels that the constraints
refer to) is tested instead, for B and G:
  - paired t test across pathways, with mean difference and 95% CI (unadjusted p)
  - Welch's t over the runs within each pathway (Holm over all computable tests per metric)

Usage: python stat_tests.py [--db out/results_db.sqlite] [--out-dir res/stats] [--vocab]
"""
import argparse
import sqlite3
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

HERE = Path(__file__).parent
METRICS = {"struct_sim": "Structural similarity", "cpw_score": "Constraint conformance"}
# (incl_model_guide, incl_knowl) -> condition
CONDITIONS = {(0, 0): "B", (1, 0): "G", (0, 1): "K", (1, 1): "GK"}
VS_BASELINE = [("B", c) for c in ("G", "K", "GK")]
ALL_PAIRS = list(combinations(CONDITIONS.values(), 2))


def load_runs(db_path, vocab=False):
    """Successful runs used in the paper (same selection as analyze_runs.ipynb). With `vocab`, the runs
    without constraints are those that were given the constraint vocabulary."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        df = pd.read_sql("SELECT * FROM runs", conn)
    # the same run selection as analyze_runs.ipynb
    df = df[(df["flag"] == "v5") & (df["status"] == "ok")]  # failed runs have no scores
    # without constraints, take either the runs with or without the constraint vocabulary
    df = df[(df["incl_knowl"] == 1) | (df["incl_vocab"] == int(vocab))].copy()
    df["condition"] = [CONDITIONS[(g, k)] for g, k in zip(df["incl_model_guide"], df["incl_knowl"])]
    df["optim_prmt"] = df["optim_prmt"].fillna(0).astype(int)
    return df


def select_prompts(df, optimised):
    """One set of runs per pathway and condition. With `optimised`, runs with an optimised prompt
    replace the unoptimised ones of the same pathway and condition; else they are left out."""
    if not optimised:
        return df[df["optim_prmt"] == 0]
    has_optim = df.groupby(["cpw_name", "condition"])["optim_prmt"].transform("max")
    return df[df["optim_prmt"] == has_optim]


def pathway_means(df, metric):
    """Pathways x conditions table of means over runs."""
    means = df.groupby(["cpw_name", "condition"])[metric].mean().unstack()[list(CONDITIONS.values())]
    if means.isna().any().any():
        raise ValueError(f"missing runs for {metric}:\n{means}")
    return means


def paired_tests(means, pairs):
    """Paired t test per (first, second) pair; differences are second - first. Holm over `pairs`."""
    rows = []
    for a, b in pairs:
        diff = means[b] - means[a]
        res = pg.ttest(means[b], means[a], paired=True).iloc[0]
        # pingouin rounds its CI95 to 2 decimals, so take the interval from SciPy
        ci = stats.ttest_rel(means[b], means[a]).confidence_interval()
        rows.append({"comparison": f"{b} - {a}", "mean_diff": diff.mean(), "ci_low": ci.low,
                     "ci_high": ci.high, "sd_diff": diff.std(), "min_diff": diff.min(), "max_diff": diff.max(),
                     "n_higher": int((diff > 1e-9).sum()), "n_lower": int((diff < -1e-9).sum()), "t": res["T"],
                     # d_z: one-sample d of the differences (ttest's cohen_d would be d_av)
                     "dz": pg.compute_effsize(diff, 0, eftype="cohen"), "p": res["p_val"]})
    return add_holm(pd.DataFrame(rows).set_index("comparison"))


def add_holm(res):
    """Add the Holm-adjusted p values over all rows that have a p value."""
    computable = res["p"].notna()
    res["p_holm"] = np.nan
    res.loc[computable, "p_holm"] = pg.multicomp(res.loc[computable, "p"].to_numpy(), method="holm")[1]
    return res


def friedman(means):
    res = pg.friedman(means).iloc[0]
    return {"chi2": res["Q"], "df": int(res["ddof1"]), "p": res["p_unc"], "kendall_w": res["W"]}


def wilcoxon_tests(means, pairs):
    rows = []
    for a, b in pairs:
        res = pg.wilcoxon(means[b], means[a]).iloc[0]
        rows.append({"comparison": f"{b} - {a}", "W": res["W_val"], "p": res["p_val"]})
    return add_holm(pd.DataFrame(rows).set_index("comparison"))


def welch_tests(df, metric):
    """Welch's t and Cohen's d (pooled SD) over the runs, per pathway and pair of conditions.
    Not computed (NaN) when neither condition varies. Holm over all computable tests."""
    rows = []
    for a, b in ALL_PAIRS:
        for cpw, runs in df.groupby("cpw_name"):
            x, y = (runs.loc[runs["condition"] == c, metric].to_numpy() for c in (a, b))
            row = {"comparison": f"{b} - {a}", "cpw_name": cpw, "n_first": len(x), "n_second": len(y),
                   "mean_diff": y.mean() - x.mean(), "d": np.nan, "p": np.nan}
            if np.ptp(x) > 1e-9 or np.ptp(y) > 1e-9:
                with warnings.catch_warnings():
                    # SciPy warns about precision when one of the two conditions does not vary
                    warnings.filterwarnings("ignore", message="Precision loss", category=RuntimeWarning)
                    res = pg.ttest(y, x, correction=True).iloc[0]  # correction=True: Welch
                row["d"] = pg.compute_effsize(y, x, eftype="cohen")  # pooled SD, signed
                row["p"] = res["p_val"]
            rows.append(row)
    return add_holm(pd.DataFrame(rows))


def welch_summary(res):
    """Per comparison: in how many pathways the second condition is significantly higher / lower."""
    sig = res["p_holm"] < 0.05
    res = res.assign(sig_higher=sig & (res["mean_diff"] > 0), sig_lower=sig & (res["mean_diff"] < 0),
                     not_computable=res["p"].isna())
    return res.groupby("comparison", sort=False).agg(
        sig_higher=("sig_higher", "sum"), sig_lower=("sig_lower", "sum"),
        median_d=("d", "median"), not_computable=("not_computable", "sum"))


def vocab_tests(without, with_vocab, metric):
    """Effect of adding the vocabulary (with - without), for the conditions without constraints."""
    across, within = [], []
    for c in ("B", "G"):
        a, b = (df[(df["condition"] == c) & (df["optim_prmt"] == 0)] for df in (without, with_vocab))
        x, y = (df.groupby("cpw_name")[metric].mean() for df in (a, b))
        res = pg.ttest(y, x, paired=True).iloc[0]
        ci = stats.ttest_rel(y, x).confidence_interval()
        across.append({"condition": c, "mean_without": x.mean(), "mean_with": y.mean(), "mean_diff": (y - x).mean(),
                       "ci_low": ci.low, "ci_high": ci.high, "t": res["T"], "p": res["p_val"]})
        for cpw in x.index:
            u, v = (df.loc[df["cpw_name"] == cpw, metric].to_numpy() for df in (a, b))
            row = {"condition": c, "cpw_name": cpw, "mean_diff": v.mean() - u.mean(), "p": np.nan}
            if np.ptp(u) > 1e-9 or np.ptp(v) > 1e-9:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Precision loss", category=RuntimeWarning)
                    row["p"] = pg.ttest(v, u, correction=True).iloc[0]["p_val"]
            within.append(row)
    return pd.DataFrame(across).set_index("condition"), add_holm(pd.DataFrame(within))


def show(title, table, out_dir, filename):
    print(f"\n{title}\n{table.to_string(float_format=lambda v: f'{v:.3f}')}")
    if out_dir:
        table.to_csv(out_dir / filename)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=HERE / "out" / "results_db.sqlite", type=Path)
    ap.add_argument("--out-dir", type=Path, help="also write every table as a CSV file into this folder")
    ap.add_argument("--vocab", action="store_true",
                    help="only test the effect of adding the constraint vocabulary to B and G")
    args = ap.parse_args()
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.db)
    if args.vocab:
        with_vocab = load_runs(args.db, vocab=True)
        for metric, label in METRICS.items():
            across, within = vocab_tests(runs, with_vocab, metric)
            print(f"\n----- {label}: with - without vocabulary -----")
            show("Paired t tests across pathways", across, args.out_dir, f"{metric}_vocab.csv")
            show("Welch's t within pathways (Holm over all computable tests)", within.set_index(["condition", "cpw_name"]),
                 args.out_dir, f"{metric}_vocab_per_pathway.csv")
        return
    for optimised in (False, True):
        df = select_prompts(runs, optimised)
        suffix = "_optimised" if optimised else ""
        print(f"\n{'=' * 30} {'OPTIMISED' if optimised else 'UNOPTIMISED'} PROMPTS {'=' * 30}")
        counts = df.groupby(["cpw_name", "condition"]).size()
        print(f"{df['cpw_name'].nunique()} pathways, {counts.min()}-{counts.max()} runs per pathway and condition")

        for metric, label in METRICS.items():
            means = pathway_means(df, metric)
            print(f"\n----- {label} -----")
            print("Mean per condition: " + ", ".join(f"{c} = {v:.3f}" for c, v in means.mean().items()))
            show("Paired t tests vs baseline (Holm over 3)", paired_tests(means, VS_BASELINE),
                 args.out_dir, f"{metric}_vs_baseline{suffix}.csv")
            f = friedman(means)
            print(f"\nFriedman: chi2({f['df']}) = {f['chi2']:.2f}, p = {f['p']:.3f}, Kendall's W = {f['kendall_w']:.2f}")
            show("Wilcoxon signed-rank vs baseline (Holm over 3)", wilcoxon_tests(means, VS_BASELINE),
                 args.out_dir, f"{metric}_wilcoxon{suffix}.csv")
            show("Paired t tests, all pairs (Holm over 6)", paired_tests(means, ALL_PAIRS),
                 args.out_dir, f"{metric}_all_pairs{suffix}.csv")
            if not optimised:
                welch = welch_tests(df, metric)
                if args.out_dir:
                    welch.to_csv(args.out_dir / f"{metric}_welch_per_pathway.csv", index=False)
                show("Welch's t within pathways: number of pathways (Holm over all computable tests)",
                     welch_summary(welch), args.out_dir, f"{metric}_welch_summary.csv")


if __name__ == "__main__":
    main()
