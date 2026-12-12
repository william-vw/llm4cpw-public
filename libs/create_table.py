import pandas as pd


def create_table(df, incl_optim_prmt, merge_std=False, decimals=3, std_decimals=2,
                 incl_diffs=False):
    """Clean a result table: readable row labels, optional optimised-prompt rows.
    The result is inverted (qbp names as rows, prompt variants as columns) and ends with an
    "overall" row: the average per prompt condition (column) over all qbp rows.

    df : columns are qbp names under a "mean"/"std" level, optionally under a
         leading metric level, e.g. "struct_sim" (dropped); index is either
         (incl_model_guide, incl_knowl, optim_prmt) or already the row labels.
    incl_optim_prmt : keep the two "(optimised)" rows if True, else drop them. An
         optimised prompt has optimised constraints, so it comes without (0, 1, 1) or
         with (1, 1, 1) modelling guidelines.
    merge_std : if True, combine mean and std into one "mean (std)" string per cell
         (trailing zeros dropped); otherwise keep separate mean and std columns.
    decimals : decimals the mean values are rounded to.
    std_decimals : decimals the "std" values are rounded to.
    Any of the row labels may be absent from df; diff columns are only added for
         pairs where both conditions are present.
    incl_diffs : if True, append up to three columns with the differences between the means
         of baseline, "+ modelling guidelines" and "+ knowledge constraints", each
         computed as the first condition minus the second, e.g. for "baseline vs guidelines"
         baseline - guidelines (negative = the second is higher);
         these columns are empty in the "std" rows.
    """
    labels = {
        (0, 0, 0): "baseline",
        (1, 0, 0): "+ guidelines",
        (0, 1, 0): "+ constraints",
        (1, 1, 0): "+ guidelines & constraints",
        (0, 1, 1): "+ constraints (optimised)",
        (1, 1, 1): "+ guidelines & constraints (optimised)",
    }

    table = df.copy()
    if table.columns.nlevels == 3:                       # drop e.g. "struct_sim"
        table.columns = table.columns.droplevel(0)
    if isinstance(table.index, pd.MultiIndex):           # flags -> row labels
        table.index = [labels.get(idx, idx) for idx in table.index]
    table.index.name = None

    if not incl_optim_prmt:
        table = table.drop([labels[(0, 1, 1)], labels[(1, 1, 1)]], errors="ignore")

    # inverted: qbp names as rows, prompt variants as columns, plus an "overall" row
    # (per prompt condition, the average over the qbp rows; for std, the average of the stds)
    mean, std = table["mean"].T, table["std"].T
    mean.loc["overall"], std.loc["overall"] = mean.mean(axis=0), std.mean(axis=0)

    # differences between conditions (from the unrounded means)
    diffs = pd.DataFrame(index=mean.index)
    if incl_diffs:
        base, guide, cnstr, guide_cnstr = (labels[k] for k in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
        for name, first, second in [("baseline vs guidelines", base, guide),
                                    ("baseline vs constraints", base, cnstr),
                                    ("guidelines vs constraints", guide, cnstr),
                                    ("baseline vs guidelines & constraints", base, guide_cnstr),
                                    ("guidelines vs guidelines & constraints", guide, guide_cnstr)]:
            if first in mean.columns and second in mean.columns:   # labels are optional in df
                diffs[name] = mean[first] - mean[second]

    if merge_std:
        def num(x, d):                                   # at most `d` decimals, no trailing zeros
            return f"{x:.{d}f}".rstrip("0").rstrip(".")

        def fmt(m, s):
            if pd.isna(m):
                return ""
            return num(m, decimals) if pd.isna(s) else f"{num(m, decimals)} ({num(s, std_decimals)})"

        merged = pd.DataFrame({c: [fmt(m, s) for m, s in zip(mean[c], std[c])]
                               for c in mean.columns}, index=mean.index)
        for c in diffs.columns:
            merged[c] = ["" if pd.isna(d) else num(d, decimals) for d in diffs[c]]
        return merged

    mean = pd.concat([mean, diffs], axis=1)
    return pd.concat({"mean": mean.round(decimals), "std": std.round(std_decimals)})
