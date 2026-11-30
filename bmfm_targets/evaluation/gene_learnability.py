"""
Per-gene detection and quantification metrics and group-level statistical tests.

These functions operate on the per-gene error table written by
`bmfm_targets.training.metrics.batch_prediction_metrics.get_gene_level_expression_error`
(columns `gene_err_nz_by_logits`, `gene_err_nz_null`, `gene_avg_nz_expressions`,
`gene_nz_freq`, `is_zero_roc_auc`).

Two per-gene skills are defined on their natural scales:

- detection: raw `is_zero_roc_auc`. ROC-AUC does not depend on prevalence, so it is
  not detrended. `det_dev` is the AUC minus its median over reliable genes.
- quantification: `q_skill`, the log MAE on expressed cells scaled against a
  LOWESS-smoothed conditional quantile band at the gene's expression level (see
  `quantification_skill`).

`mae_over_null` compares a gene's error to its own mean-expression baseline.
`q_skill` compares a gene's error to other genes at similar expression levels; a
positive `q_skill` does not imply `mae_over_null < 1`.
"""

from collections.abc import Sequence
from importlib import resources

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

GENE_ANNOTATIONS_FILE = "gene_families.csv"

MHC_FAMILIES = (
    "MHC Class I (Classical)",
    "MHC Class II",
    "MHC Class I (Non-Classical)",
    "MHC / Antigen Presentation (Other)",
)
MHC_AGGREGATE = "MHC / Antigen Presentation"


def load_gene_annotations(
    aggregate_mhc: bool = False, normalize_case: bool = True
) -> pd.DataFrame:
    """
    Load the packaged gene functional-family and expression-category annotations.

    Returns 19,027 human genes with two annotations built from public databases by
    `bmfm_targets.evaluation.gene_annotations.build`:

    - `family`: one of 34 biochemical or functional gene families derived from Gene
      Ontology branches, TFClass superclasses, and HGNC symbol prefixes (or
      `"Unclassified"`).
    - `expr_regime`: one of five expression categories — `"constitutive"` (Eisenberg
      housekeeping genes), `"identity_associated"` (Human Protein Atlas cell-type or
      group-enriched genes), `"state_cell_cycle"` (GO cell cycle, excluding cell-type
      enriched), `"state_dissociation"` (immediate-early, heat-shock, and unfolded-
      protein response genes, excluding cell-type enriched), or `"unassigned"`.

    Args:
    ----
        aggregate_mhc: merge the four MHC sub-families (3-13 genes each) into a
            single `"MHC / Antigen Presentation"` family (23 genes).
        normalize_case: upper-case gene symbols (`C1orf74` -> `C1ORF74`) for
            joining to upper-cased per-gene tables.

    Returns:
    -------
        DataFrame with columns `gene`, `family`, `expr_regime`, sorted by gene.

    """
    path = resources.files("bmfm_targets.evaluation.resources").joinpath(
        GENE_ANNOTATIONS_FILE
    )
    with resources.as_file(path) as p:
        table = pd.read_csv(p, keep_default_na=False)
    if normalize_case:
        table["gene"] = table["gene"].str.upper()
    if aggregate_mhc:
        table["family"] = table["family"].replace(
            dict.fromkeys(MHC_FAMILIES, MHC_AGGREGATE)
        )
    return table


def mae_over_null(
    per_gene: pd.DataFrame,
    err_col: str = "gene_err_nz_by_logits",
    null_col: str = "gene_err_nz_null",
) -> pd.Series:
    """
    Per-gene MAE on expressed cells divided by the MAE of predicting the gene's mean.

    The null baseline predicts each gene's mean non-zero expression for every
    expressed cell. Values below 1 beat that constant per-gene prediction.

    `err_col` defaults to the raw regression output (`gene_err_nz_by_logits`). The
    zero-gated prediction (`gene_err_nz`) sets predicted expression to zero wherever
    the binary detection head fires, mixing detection mistakes into the error on
    expressed cells; use the raw regression column when evaluating quantification.
    """
    missing = [c for c in (err_col, null_col) if c not in per_gene.columns]
    if missing:
        raise KeyError(f"per-gene table is missing columns {missing}")
    return (per_gene[err_col] / per_gene[null_col]).rename("mae_over_null")


def quantification_skill(
    log_expr,
    log_mae,
    n_bins: int = 40,
    frac_q: float = 0.4,
    q: Sequence[float] = (0.10, 0.50, 0.90),
) -> pd.DataFrame:
    """
    Score each gene's log MAE relative to genes at the same expression level.

    Log MAE increases with expression level, so raw MAE mostly ranks genes by mean
    expression. This function removes that trend non-parametrically:

    1. Sort genes by `log_expr` and split them into `n_bins` equal-count bins.
    2. In each bin, take the `q[0]`, `q[1]`, `q[2]` quantiles of `log_mae`.
    3. Smooth each quantile curve against the bin mean expression with LOWESS
       (`frac=frac_q`, 3 iterations) and interpolate it back to every gene,
       holding end values constant outside the bin range.
    4. Residual = log MAE - smoothed median. Scale negative residuals by the
       lower half-band (median - low) and positive ones by the upper half-band
       (high - median).

    `q_skill` is the negated scaled residual, so higher is better: 0 is typical
    for the gene's expression level, +1 sits on the low-error quantile curve, and
    -1 sits on the high-error quantile curve.

    `q_skill` is expression-detrended rather than null-referenced: a high `q_skill`
    means low error compared to peers of similar expression, regardless of whether
    the gene beats its own per-gene mean null (`mae_over_null`).

    Args:
    ----
        log_expr: per-gene log mean expression on expressed cells.
        log_mae: per-gene log MAE on expressed cells.
        n_bins: number of equal-count expression bins.
        frac_q: LOWESS span, as a fraction of the bins.
        q: (low, median, high) quantiles that define the band.

    Returns:
    -------
        DataFrame indexed like `log_expr` (if it is a Series) with columns
        `q_skill`, `trend` (smoothed median), `lo`, `hi` (band edges), `win`
        (log MAE at or below the low curve), `los` (at or above the high curve).

    """
    import statsmodels.api as sm

    index = log_expr.index if isinstance(log_expr, pd.Series) else None
    x = np.asarray(log_expr, dtype=float)
    y = np.asarray(log_mae, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("log_expr and log_mae must be 1-D and the same length")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("log_expr and log_mae must be finite; drop NaN/inf first")
    if len(x) < 2 * n_bins:
        raise ValueError(f"need at least {2 * n_bins} genes for {n_bins} bins")
    q_lo, q_md, q_hi = q

    order = np.argsort(x)
    xs, ys = x[order], y[order]
    bins = np.array_split(np.arange(len(xs)), n_bins)
    bin_x = np.array([xs[b].mean() for b in bins])

    def smoothed(quantile: float) -> np.ndarray:
        bin_q = np.array([np.percentile(ys[b], quantile * 100) for b in bins])
        curve = sm.nonparametric.lowess(
            bin_q, bin_x, frac=frac_q, it=3, return_sorted=False
        )
        return np.interp(x, bin_x, curve)

    lo, md, hi = smoothed(q_lo), smoothed(q_md), smoothed(q_hi)
    half_lo = np.abs(md - lo).clip(1e-8)
    half_hi = np.abs(hi - md).clip(1e-8)
    resid = y - md
    z = np.where(resid < 0, resid / half_lo, resid / half_hi)
    return pd.DataFrame(
        {
            "q_skill": -z,
            "trend": md,
            "lo": lo,
            "hi": hi,
            "win": y <= lo,
            "los": y >= hi,
        },
        index=index,
    )


def gene_skill_table(
    per_gene: pd.DataFrame,
    min_nz_freq: int = 50,
    err_col: str = "gene_err_nz_by_logits",
    null_col: str = "gene_err_nz_null",
    expr_col: str = "gene_avg_nz_expressions",
    nz_freq_col: str = "gene_nz_freq",
    auc_col: str = "is_zero_roc_auc",
) -> pd.DataFrame:
    """
    Compute per-gene detection and quantification skills for reliable genes.

    Keeps genes expressed in at least `min_nz_freq` evaluation cells with non-null
    detection and regression metrics, then adds:

    - `det_auc`: raw `is_zero` ROC-AUC; `det_dev`: AUC minus its median.
    - `det_win` / `det_los`: AUC at or above the 90th / at or below the 10th
      percentile.
    - `mae_over_null`: see `mae_over_null`.
    - `log_gt`, `log_mae`: natural logs of expression and error, clipped below
      at 1e-4 and 1e-6.
    - `q_skill`, `q_win`, `q_los`: see `quantification_skill`.

    Column defaults match the output of `get_gene_level_expression_error`.
    """
    table = per_gene[per_gene[nz_freq_col] >= min_nz_freq].copy()
    table = table.dropna(subset=[auc_col, err_col, null_col, expr_col])

    auc = table[auc_col].astype(float)
    det_lo, det_hi = np.percentile(auc, [10, 90])
    table["det_auc"] = auc
    table["det_dev"] = auc - auc.median()
    table["det_win"] = auc >= det_hi
    table["det_los"] = auc <= det_lo

    table["mae_over_null"] = mae_over_null(table, err_col, null_col)
    table["log_gt"] = np.log(table[expr_col].astype(float).clip(lower=1e-4))
    table["log_mae"] = np.log(table[err_col].astype(float).clip(lower=1e-6))
    skill = quantification_skill(table["log_gt"], table["log_mae"])
    table["q_skill"] = skill["q_skill"]
    table["q_win"] = skill["win"]
    table["q_los"] = skill["los"]
    return table


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg false-discovery-rate adjusted p-values (q-values), in input order."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    out = np.empty(n)
    out[order] = ranked
    return out


def _align_gene_series(first: pd.Series, second: pd.Series) -> pd.DataFrame:
    if first.index.has_duplicates or second.index.has_duplicates:
        raise ValueError("Gene index must be unique")
    joined = pd.concat({"first": first, "second": second}, axis=1, join="inner")
    joined = joined.dropna(subset=["first", "second"])
    if joined.empty:
        raise ValueError(
            "The two series share no genes with non-null values; check that both "
            "are indexed by gene symbol in the same case"
        )
    return joined


def _ks_vs_pool(pool_sorted: np.ndarray, sample_sorted: np.ndarray) -> np.ndarray:
    """
    Two-sample KS statistic of each sorted sample (last axis) against the pool.

    The sample CDF only jumps at sample points, so the supremum of
    |F_sample - F_pool| is reached at a sample point: either just after it
    (F_sample = i/n vs the right-continuous F_pool) or just before it
    (F_sample = (i-1)/n vs the left limit of F_pool). Both sides are needed.
    """
    m = len(pool_sorted)
    n = sample_sorted.shape[-1]
    upper = np.arange(1, n + 1) / n
    lower = np.arange(0, n) / n
    pool_right = np.searchsorted(pool_sorted, sample_sorted, side="right") / m
    pool_left = np.searchsorted(pool_sorted, sample_sorted, side="left") / m
    d_plus = np.max(upper - pool_right, axis=-1)
    d_minus = np.max(pool_left - lower, axis=-1)
    return np.maximum(d_plus, d_minus)


def _random_set_null(
    pool_sorted: np.ndarray,
    group_vals: np.ndarray,
    rng: np.random.Generator,
    n_draws: int,
    chunk: int,
) -> tuple[float, float, float, float]:
    """Observed median and KS of one group, with Monte Carlo p-values."""
    m = len(pool_sorted)
    n = len(group_vals)
    obs_med = float(np.median(group_vals))
    obs_ks = float(_ks_vs_pool(pool_sorted, np.sort(group_vals)))

    ge_med = le_med = ge_ks = 0
    done = 0
    while done < n_draws:
        c = min(chunk, n_draws - done)
        draws = np.sort(pool_sorted[rng.integers(0, m, size=(c, n))], axis=1)
        null_med = np.median(draws, axis=1)
        ge_med += int(np.sum(null_med >= obs_med - 1e-12))
        le_med += int(np.sum(null_med <= obs_med + 1e-12))
        null_ks = _ks_vs_pool(pool_sorted, draws)
        ge_ks += int(np.sum(null_ks >= obs_ks - 1e-12))
        done += c

    p_med = min(
        1.0, 2 * min((1 + le_med) / (n_draws + 1), (1 + ge_med) / (n_draws + 1))
    )
    p_ks = (1 + ge_ks) / (n_draws + 1)
    return obs_med, p_med, obs_ks, p_ks


def compare_groups_to_random_sets(
    values: pd.Series,
    groups: pd.Series,
    n_draws: int = 20000,
    q_thresh: float = 0.05,
    min_ks: float = 0.10,
    min_size: int = 10,
    seed: int = 0,
    chunk: int = 1000,
) -> pd.DataFrame:
    """
    Test whether each gene group's median and distribution differ from random gene sets.

    The pool contains every gene present in both `values` and `groups` with non-null
    entries. For each group with at least `min_size` genes, `n_draws` random gene
    sets of the same size are sampled with replacement from the pool to compare:

    - the group median against the random-set medians (two-sided Monte Carlo p-value,
      +1 corrected);
    - the two-sample Kolmogorov-Smirnov distance between the group and the pool
      against the random-set KS distances (one-sided Monte Carlo p-value, +1
      corrected).

    Sampling with replacement widens the null slightly when a group is a large
    fraction of the pool, making the test conservative for the largest groups.

    p-values are Benjamini-Hochberg adjusted across the groups tested in this call
    (apply `bh_fdr` to concatenated p-values to correct across calls). `significant` is
    True when `q_median < q_thresh` and `ks >= min_ks`; the minimum KS distance
    excludes very large groups whose distribution closely matches the pool despite a
    small, statistically detectable median shift.

    Args:
    ----
        values: numeric per-gene metric, indexed by gene.
        groups: group label per gene, indexed by gene. Genes missing from either
            series are dropped.
        n_draws: Monte Carlo random-set draws per group.
        q_thresh: Benjamini-Hochberg q-value threshold for the median test.
        min_ks: minimum two-sample KS statistic required for `significant`.
        min_size: minimum number of genes in a group to test.
        seed: random seed for the Monte Carlo draws.
        chunk: draws evaluated per vectorised block; bounds memory at `chunk * n`
            floats.

    Returns:
    -------
        DataFrame with one row per tested group, sorted by `group`:
        `group`, `n`, `pool_median`, `median`, `median_diff`, `p_median`,
        `q_median`, `ks`, `p_ks`, `q_ks`, `significant`.

    """
    if min_size < 1:
        raise ValueError("min_size must be at least 1")
    if n_draws < 1:
        raise ValueError("n_draws must be at least 1")
    joined = _align_gene_series(values, groups)
    vals = joined["first"].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("values must be finite; drop inf first")

    columns = [
        "group",
        "n",
        "pool_median",
        "median",
        "median_diff",
        "p_median",
        "q_median",
        "ks",
        "p_ks",
        "q_ks",
        "significant",
    ]
    if len(vals) == 0:
        return pd.DataFrame(columns=columns)

    pool_sorted = np.sort(vals)
    pool_median = float(np.median(pool_sorted))
    counts = joined["second"].value_counts()
    tested = sorted(counts[counts >= min_size].index)

    rng = np.random.default_rng(seed)
    rows = []
    for grp in tested:
        grp_vals = vals[(joined["second"] == grp).to_numpy()]
        med, p_med, ks, p_ks = _random_set_null(
            pool_sorted, grp_vals, rng, n_draws, chunk
        )
        rows.append(
            {
                "group": grp,
                "n": len(grp_vals),
                "pool_median": pool_median,
                "median": med,
                "median_diff": med - pool_median,
                "p_median": p_med,
                "ks": ks,
                "p_ks": p_ks,
            }
        )
    base_cols = [c for c in columns if c not in ("q_median", "q_ks", "significant")]
    out = pd.DataFrame(rows, columns=base_cols)
    out["q_median"] = bh_fdr(out["p_median"])
    out["q_ks"] = bh_fdr(out["p_ks"])
    out["significant"] = (out["q_median"] < q_thresh) & (out["ks"] >= min_ks)
    return out[columns]


def mannwhitney_one_vs_rest(
    values: pd.Series,
    groups: pd.Series,
    min_size: int = 10,
    reference: str | None = None,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """
    Compare each gene group against all remaining genes (or a reference group) by rank sum.

    Runs a Mann-Whitney U test for every group with at least `min_size` non-null
    observations. By default (`reference=None`), each group is compared against all
    other genes in the shared index, including genes belonging to groups smaller
    than `min_size`. When `reference` is set to a group name, every other eligible
    group is compared against `reference` instead.

    `rank_biserial` is `2 * U / (n * n_rest) - 1`, which ranges from -1 (every value
    in the group is smaller than every comparison value) through 0 (no stochastic
    dominance) to +1 (every value in the group exceeds every comparison value).

    Args:
    ----
        values: numeric per-gene metric, indexed by gene.
        groups: group label per gene, indexed by gene. Genes missing from either
            series are dropped.
        min_size: minimum number of genes in a group to test.
        reference: optional group label used as the comparison set instead of all
            other genes. Excluded from the tested rows when set.
        alternative: `"two-sided"`, `"greater"`, or `"less"`, passed to
            `scipy.stats.mannwhitneyu`.

    Returns:
    -------
        DataFrame with one row per tested group, sorted by `group`:
        `group`, `n`, `n_rest`, `median`, `rest_median`, `median_diff`, `u_stat`,
        `rank_biserial`, `p_value`, `q_value`.

        `q_value` is the Benjamini-Hochberg adjustment of `p_value` across the
        groups in this call. To correct across several calls (for example two
        skills, or two gene sets), apply `bh_fdr` to their concatenated `p_value`
        columns.

    """
    if min_size < 1:
        raise ValueError("min_size must be at least 1")
    joined = _align_gene_series(values, groups)
    vals = joined["first"].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("values must be finite; drop inf first")
    grp_series = joined["second"]

    if reference is not None:
        ref_vals = vals[(grp_series == reference).to_numpy()]
        if len(ref_vals) == 0:
            raise ValueError(f"Reference group {reference!r} has no observations")
        counts = grp_series[grp_series != reference].value_counts()
    else:
        ref_vals = None
        counts = grp_series.value_counts()

    tested = sorted(counts[counts >= min_size].index)
    rows = []
    for grp in tested:
        in_grp = (grp_series == grp).to_numpy()
        grp_vals = vals[in_grp]
        rest_vals = ref_vals if ref_vals is not None else vals[~in_grp]
        if len(rest_vals) == 0:
            raise ValueError(
                f"Group {grp!r} contains all observations; cannot compare against rest"
            )
        res = mannwhitneyu(grp_vals, rest_vals, alternative=alternative)
        n_grp, n_rest = len(grp_vals), len(rest_vals)
        med_grp = float(np.median(grp_vals))
        med_rest = float(np.median(rest_vals))
        u_stat = float(res.statistic)
        rows.append(
            {
                "group": grp,
                "n": n_grp,
                "n_rest": n_rest,
                "median": med_grp,
                "rest_median": med_rest,
                "median_diff": med_grp - med_rest,
                "u_stat": u_stat,
                "rank_biserial": 2.0 * u_stat / (n_grp * n_rest) - 1.0,
                "p_value": float(res.pvalue),
            }
        )
    columns = [
        "group",
        "n",
        "n_rest",
        "median",
        "rest_median",
        "median_diff",
        "u_stat",
        "rank_biserial",
        "p_value",
        "q_value",
    ]
    out = pd.DataFrame(rows, columns=columns[:-1])
    out["q_value"] = bh_fdr(out["p_value"])
    return out[columns]


def fisher_group_enrichment(
    hits: pd.Series,
    groups: pd.Series,
    min_size: int = 10,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """
    Test each gene group for over- or under-representation of a boolean gene set.

    For each group with at least `min_size` genes, forms the 2x2 contingency table
    of `(in group, outside group) x (hit, non-hit)` over all genes present in both
    `hits` and `groups` (including genes in groups smaller than `min_size`) and runs
    Fisher's exact test.

    `odds_ratio` is `(a * d) / (b * c)` where `a` and `b` are hits and non-hits in
    the group and `c` and `d` are hits and non-hits outside it (`0.0` when `a == 0`
    and `b * c > 0`, `inf` when `b == 0` or `c == 0` with `a * d > 0`).
    `log2_odds_ratio` is `log2(odds_ratio)`, positive for enrichment and negative
    for depletion.

    Args:
    ----
        hits: boolean (True/False or 0/1) per-gene indicator, indexed by gene.
        groups: group label per gene, indexed by gene. Genes missing from either
            series are dropped.
        min_size: minimum number of genes in a group to test.
        alternative: `"two-sided"`, `"greater"`, or `"less"`, passed to
            `scipy.stats.fisher_exact`.

    Returns:
    -------
        DataFrame with one row per tested group, sorted by `group`:
        `group`, `n`, `n_hits`, `hit_rate`, `rest_rate`, `odds_ratio`,
        `log2_odds_ratio`, `p_value`, `q_value`.

        `q_value` is the Benjamini-Hochberg adjustment of `p_value` across the
        groups in this call. To correct across several calls (for example two
        skills, or two gene sets), apply `bh_fdr` to their concatenated `p_value`
        columns.

    """
    if min_size < 1:
        raise ValueError("min_size must be at least 1")
    joined = _align_gene_series(hits, groups)
    if not set(joined["first"].unique()).issubset({False, True}):
        raise ValueError("hits must contain only boolean values (True/False or 0/1)")

    hit_arr = joined["first"].to_numpy(dtype=bool)
    grp_series = joined["second"]
    total_n = len(hit_arr)
    total_hits = int(hit_arr.sum())
    counts = grp_series.value_counts()
    tested = sorted(counts[counts >= min_size].index)

    rows = []
    for grp in tested:
        in_grp = (grp_series == grp).to_numpy()
        n_grp = int(in_grp.sum())
        n_rest = total_n - n_grp
        if n_rest == 0:
            raise ValueError(
                f"Group {grp!r} contains all observations; cannot compare against rest"
            )
        a = int((in_grp & hit_arr).sum())
        b = n_grp - a
        c = total_hits - a
        d = n_rest - c
        res = fisher_exact([[a, b], [c, d]], alternative=alternative)
        odds_ratio = float(res.statistic)
        with np.errstate(divide="ignore"):
            log2_or = float(np.log2(odds_ratio))
        rows.append(
            {
                "group": grp,
                "n": n_grp,
                "n_hits": a,
                "hit_rate": a / n_grp,
                "rest_rate": c / n_rest,
                "odds_ratio": odds_ratio,
                "log2_odds_ratio": log2_or,
                "p_value": float(res.pvalue),
            }
        )
    columns = [
        "group",
        "n",
        "n_hits",
        "hit_rate",
        "rest_rate",
        "odds_ratio",
        "log2_odds_ratio",
        "p_value",
        "q_value",
    ]
    out = pd.DataFrame(rows, columns=columns[:-1])
    out["q_value"] = bh_fdr(out["p_value"])
    return out[columns]
