"""Plots of the per-gene and per-group skills from `bmfm_targets.evaluation.gene_learnability`."""

import inspect
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from bmfm_targets.evaluation.gene_learnability import quantification_skill

WIN_COLOR, LOSS_COLOR = "#2ca25f", "#de2d26"
DETECTION_COLOR, QUANTIFICATION_COLOR = "#3b6fb0", "#3a9c54"


def plot_error_vs_expression(skills: pd.DataFrame, ax=None):
    """Plot MAE on expressed cells against log expression with the smoothed quantile band."""
    ax = ax or plt.gca()
    band = quantification_skill(skills["log_gt"], skills["log_mae"])
    worst = skills["q_skill"] <= skills["q_skill"].quantile(0.10)
    color = np.select([skills["q_win"], worst], [WIN_COLOR, LOSS_COLOR], "#c8ccd0")
    ax.scatter(skills["log_gt"], np.exp(skills["log_mae"]), s=3, c=color)
    order = np.argsort(skills["log_gt"].to_numpy())
    x = skills["log_gt"].to_numpy()[order]
    for column, style in (("trend", "-"), ("lo", "--"), ("hi", "--")):
        ax.plot(x, np.exp(band[column].to_numpy()[order]), style, color="black")
    ax.set(yscale="log", xlabel="log mean expression", ylabel="MAE on expressed cells")
    return ax


def plot_detection_vs_quantification(skills: pd.DataFrame, ax=None):
    """Plot detection ROC-AUC against quantification skill; return `(ax, spearman_rho)`."""
    ax = ax or plt.gca()
    rho = spearmanr(skills["det_auc"], skills["q_skill"])[0]
    points = ax.scatter(
        skills["det_auc"], skills["q_skill"], c=skills["log_gt"], s=4, alpha=0.45
    )
    ax.figure.colorbar(points, ax=ax, label="log mean expression")
    ax.set_ylim(np.percentile(skills["q_skill"], [1, 99]))
    ax.set(xlabel="detection ROC-AUC", ylabel="quantification skill")
    ax.set_title(f"Spearman rho = {rho:.2f}")
    return ax, rho


def group_median_intervals(
    comparison: pd.DataFrame, level: float = 0.95
) -> pd.DataFrame:
    """
    Normal-equivalent confidence intervals for group median differences from the gene pool.

    Converts each group's two-sided `p_median` from `compare_groups_to_random_sets`
    into the Gaussian standard error `|median_diff| / z_(1 - p/2)` that yields the
    same p-value, so the `level` interval excludes zero if and only if the
    unadjusted `p_median < 1 - level`.

    Args:
    ----
        comparison: output of
            `bmfm_targets.evaluation.gene_learnability.compare_groups_to_random_sets`.
        level: confidence level in `(0, 1)`.

    Returns:
    -------
        DataFrame indexed by group with columns `median` (difference from the pool
        median), `low`, `high`, `n`.

    """
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    missing = [
        c
        for c in ("group", "n", "median_diff", "p_median")
        if c not in comparison.columns
    ]
    if missing:
        raise KeyError(f"comparison table is missing columns {missing}")
    z = norm.ppf(1 - comparison["p_median"].clip(lower=1e-4) / 2).clip(min=0.01)
    half = norm.ppf(0.5 + level / 2) * comparison["median_diff"].abs().to_numpy() / z
    center = comparison["median_diff"].to_numpy()
    return pd.DataFrame(
        {"median": center, "low": center - half, "high": center + half},
        index=comparison["group"].to_numpy(),
    ).assign(n=comparison["n"].to_numpy())


def plot_group_median_intervals(
    quantification: pd.DataFrame, detection: pd.DataFrame, groups=None, ax=None
):
    """
    Plot group median-difference intervals for quantification and detection on twin x-axes.

    Groups are ordered from lowest to highest quantification median difference;
    `groups` optionally restricts which groups are drawn.
    """
    ax = ax or plt.gca()
    twin = ax.twiny()
    shown = quantification.index if groups is None else pd.Index(groups)
    order = quantification.loc[shown].sort_values("median").index
    rows = np.arange(len(order))
    for axis, table, shift, color in (
        (ax, quantification.loc[order], -0.17, QUANTIFICATION_COLOR),
        (twin, detection.loc[order], 0.17, DETECTION_COLOR),
    ):
        axis.hlines(rows + shift, table["low"], table["high"], color=color, lw=2.5)
        axis.scatter(table["median"], rows + shift, color=color)
        limit = max(float(np.abs(table[["low", "high"]].to_numpy()).max()) * 1.1, 1e-6)
        axis.set_xlim(-limit, limit)
        axis.tick_params(axis="x", colors=color)
    ax.axvline(0, color="#444444", ls="--")
    ax.set_yticks(rows, [f"{g} (n={quantification.n[g]})" for g in order])
    ax.set_xlabel("median quantification skill - pool", color=QUANTIFICATION_COLOR)
    twin.set_xlabel("median detection AUC - pool", color=DETECTION_COLOR)
    return ax


def plot_skills_by_group(
    skills: pd.DataFrame,
    groups: pd.Series,
    order: Sequence[str] | None = None,
    min_size: int = 10,
    axes=None,
):
    """
    Plot side-by-side horizontal boxplots of detection AUC and quantification skill by group.

    Aligns `skills` (`det_auc`, `q_skill`) with `groups` on their shared gene index
    and draws groups with at least `min_size` genes. Dashed vertical lines mark the
    overall median across all shared genes on each panel.

    Args:
    ----
        skills: output of `bmfm_targets.evaluation.gene_learnability.gene_skill_table`.
        groups: group label per gene (for example `expr_regime` or `family`),
            indexed by gene.
        order: explicit bottom-to-top group order. Defaults to ascending median
            `q_skill` so the highest-skill group sits at the top.
        min_size: minimum number of genes required to include a group.
        axes: optional pair of Matplotlib axes `(ax_detection, ax_quantification)`.

    Returns:
    -------
        Tuple `(ax_detection, ax_quantification)`.

    """
    if skills.index.has_duplicates or groups.index.has_duplicates:
        raise ValueError("Gene index must be unique")
    joined = skills[["det_auc", "q_skill"]].join(groups.rename("group"), how="inner")
    joined = joined.dropna(subset=["det_auc", "q_skill", "group"])
    counts = joined["group"].value_counts()

    if order is None:
        eligible = counts[counts >= min_size].index
        medians = (
            joined[joined["group"].isin(eligible)].groupby("group")["q_skill"].median()
        )
        shown = medians.sort_values().index.tolist()
    else:
        shown = [g for g in order if counts.get(g, 0) >= min_size]

    if not shown:
        raise ValueError(f"No groups with at least {min_size} genes")

    if axes is None:
        _, axes = plt.subplots(
            1, 2, figsize=(10, max(3.0, 0.55 * len(shown) + 1.2)), sharey=True
        )
    ax_det, ax_quant = axes
    horiz_kw = (
        {"orientation": "horizontal"}
        if "orientation" in inspect.signature(ax_det.boxplot).parameters
        else {"vert": False}
    )

    rows = np.arange(len(shown))
    labels = [f"{g} (n={int(counts[g])})" for g in shown]
    for axis, col, xlabel, color in (
        (ax_det, "det_auc", "detection ROC-AUC", DETECTION_COLOR),
        (ax_quant, "q_skill", "quantification skill", QUANTIFICATION_COLOR),
    ):
        series_by_group = [
            joined.loc[joined["group"] == g, col].to_numpy() for g in shown
        ]
        boxes = axis.boxplot(
            series_by_group,
            positions=rows,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "lw": 1.4},
            **horiz_kw,
        )
        for patch in boxes["boxes"]:
            patch.set(facecolor=color, alpha=0.75)
        axis.axvline(joined[col].median(), color="#444444", ls="--", lw=1.0)
        axis.set_xlabel(xlabel)

    ax_det.set_yticks(rows, labels)
    if ax_quant.get_shared_y_axes().joined(ax_det, ax_quant):
        ax_quant.tick_params(axis="y", labelleft=False)
    else:
        ax_quant.set_yticks(rows, labels)
    return ax_det, ax_quant


def group_median_trajectories(
    per_checkpoint: dict[float, pd.DataFrame], groups: pd.Series, column: str
) -> pd.DataFrame:
    """
    Compute the median of `column` within each gene group at every checkpoint.

    Args:
    ----
        per_checkpoint: mapping from training step or epoch to a per-gene DataFrame
            indexed by gene.
        groups: group label per gene, indexed by gene.
        column: column in each checkpoint table to summarise.

    Returns:
    -------
        Checkpoints x groups DataFrame of medians, sorted by checkpoint key.

    """
    medians = {
        step: table[column].groupby(groups.reindex(table.index)).median()
        for step, table in per_checkpoint.items()
    }
    return pd.DataFrame(medians).T.sort_index()


def rank_trajectories(
    trajectories: pd.DataFrame, higher_is_better: bool
) -> pd.DataFrame:
    """Rank groups at each checkpoint (1 = best)."""
    return trajectories.rank(axis=1, ascending=not higher_is_better)


def plot_group_trajectories(trajectories: pd.DataFrame, highlight: list[str], ax=None):
    """Plot group trajectories over training with selected groups highlighted."""
    ax = ax or plt.gca()
    rest = trajectories.columns.difference(highlight)
    ax.plot(trajectories.index, trajectories[rest], color="#dcdcdc", lw=0.7)
    for group in highlight:
        ax.plot(trajectories.index, trajectories[group], lw=2.2, label=group)
    ax.legend(frameon=False)
    return ax


def plot_model_agreement(first: pd.Series, second: pd.Series, ax=None):
    """Plot one per-gene metric under two models; return `(ax, spearman_rho)`."""
    ax = ax or plt.gca()
    both = pd.concat([first, second], axis=1, join="inner").dropna()
    rho = spearmanr(both.iloc[:, 0], both.iloc[:, 1])[0]
    ax.scatter(both.iloc[:, 0], both.iloc[:, 1], s=4, alpha=0.25)
    low, high = np.percentile(both.to_numpy(), [0.5, 99.5])
    ax.plot([low, high], [low, high], "k--", lw=0.8)
    ax.set(xlabel=first.name, ylabel=second.name)
    ax.set_title(f"Spearman rho = {rho:.2f} (n = {len(both):,})")
    return ax, rho
