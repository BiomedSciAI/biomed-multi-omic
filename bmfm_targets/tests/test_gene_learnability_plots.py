import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from bmfm_targets.evaluation import gene_learnability_plots as glp
from bmfm_targets.evaluation.gene_learnability import gene_skill_table
from bmfm_targets.evaluation.predictions import constant_prediction_macro_f1


@pytest.fixture()
def skills():
    rng = np.random.default_rng(0)
    n = 400
    expr = np.exp(rng.normal(size=n))
    err = expr * np.exp(rng.normal(0, 0.2, n))
    table = pd.DataFrame(
        {
            "gene_avg_nz_expressions": expr,
            "gene_err_nz_by_logits": err,
            "gene_err_nz_null": err * 2,
            "gene_nz_freq": 100,
            "is_zero_roc_auc": rng.uniform(0.6, 0.9, n),
        },
        index=[f"g{i}" for i in range(n)],
    )
    return gene_skill_table(table)


@pytest.fixture(autouse=True)
def _close_figures():
    plt.figure()
    yield
    plt.close("all")


def test_error_band_lies_on_the_axes(skills):
    ax = glp.plot_error_vs_expression(skills)
    trend, low, high = (line.get_ydata() for line in ax.lines)
    assert (low < trend).all()
    assert (trend < high).all()
    assert len(ax.collections[0].get_offsets()) == len(skills)


def test_detection_vs_quantification_rho(skills):
    skills["det_auc"] = -skills["q_skill"] ** 3
    assert glp.plot_detection_vs_quantification(skills)[1] == pytest.approx(-1)


def test_group_median_intervals_exclude_zero_only_when_significant():
    comparison = pd.DataFrame(
        {
            "group": ["edge", "strong", "null"],
            "n": [10, 20, 30],
            "median_diff": [0.5, -1.0, 0.1],
            "p_median": [0.05, 0.001, 0.8],
        }
    )
    table = glp.group_median_intervals(comparison)
    assert table.loc["edge", "low"] == pytest.approx(0)
    assert table.loc["edge", "high"] == pytest.approx(1)
    assert table.loc["strong", "high"] < 0
    assert table.loc["null", "low"] < 0 < table.loc["null", "high"]
    ax = glp.plot_group_median_intervals(table, table, groups=["edge", "strong"])
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["strong (n=20)", "edge (n=10)"]

    with pytest.raises(ValueError, match="level"):
        glp.group_median_intervals(comparison, level=1.0)
    with pytest.raises(KeyError, match="median_diff"):
        glp.group_median_intervals(pd.DataFrame({"group": ["a"]}))


def test_plot_skills_by_group_orders_filters_and_marks_medians(skills):
    labels = np.array(["unassigned"] * len(skills), dtype=object)
    labels[:60] = "constitutive"
    labels[60:110] = "identity_associated"
    labels[110:115] = "too_small"
    groups = pd.Series(labels, index=skills.index)

    # Give constitutive higher quantification skill and identity higher detection AUC.
    skills = skills.copy()
    skills.loc[groups == "constitutive", "q_skill"] += 2.0
    skills.loc[groups == "constitutive", "det_auc"] = 0.62
    skills.loc[groups == "identity_associated", "q_skill"] -= 2.0
    skills.loc[groups == "identity_associated", "det_auc"] = 0.94

    ax_det, ax_quant = glp.plot_skills_by_group(skills, groups, min_size=10)
    tick_labels = [t.get_text() for t in ax_det.get_yticklabels()]
    assert tick_labels == [
        "identity_associated (n=50)",
        "unassigned (n=285)",
        "constitutive (n=60)",
    ]
    assert len(ax_det.patches) == 3
    assert len(ax_quant.patches) == 3

    assert ax_det.lines[-1].get_xdata()[0] == pytest.approx(skills["det_auc"].median())
    assert ax_quant.lines[-1].get_xdata()[0] == pytest.approx(
        skills["q_skill"].median()
    )

    # Explicit order and independent axes populate labels on both panels while
    # keeping the reference line at the full-pool median.
    _, (custom_det, custom_quant) = plt.subplots(1, 2)
    glp.plot_skills_by_group(
        skills,
        groups,
        order=["constitutive", "identity_associated", "too_small"],
        min_size=10,
        axes=(custom_det, custom_quant),
    )
    expected_custom = ["constitutive (n=60)", "identity_associated (n=50)"]
    assert [t.get_text() for t in custom_det.get_yticklabels()] == expected_custom
    assert [t.get_text() for t in custom_quant.get_yticklabels()] == expected_custom
    assert custom_det.lines[-1].get_xdata()[0] == pytest.approx(
        skills["det_auc"].median()
    )

    with pytest.raises(ValueError, match="No groups"):
        glp.plot_skills_by_group(skills, groups, min_size=1000)
    dup = pd.Series(["a", "a"], index=["g0", "g0"])
    with pytest.raises(ValueError, match="unique"):
        glp.plot_skills_by_group(skills, dup)


def test_group_median_trajectories_and_ranks_known_case():
    groups = pd.Series({"g1": "A", "g2": "A", "g3": "B"})
    tables = {
        2: pd.DataFrame({"err": [1.0, 3.0, 5.0]}, index=["g1", "g2", "g3"]),
        1: pd.DataFrame({"err": [9.0, 9.0, 4.0]}, index=["g1", "g2", "g3"]),
    }
    traj = glp.group_median_trajectories(tables, groups, "err")
    assert traj.index.tolist() == [1, 2]
    assert traj["A"].tolist() == [9, 2]
    assert traj["B"].tolist() == [4, 5]
    assert glp.rank_trajectories(traj, False)["A"].tolist() == [2, 1]
    assert glp.rank_trajectories(traj, True)["A"].tolist() == [1, 2]
    ax = glp.plot_group_trajectories(traj, ["A"])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["A"]


def test_model_agreement_uses_shared_genes():
    a = pd.Series({"g1": 1.0, "g2": 2.0, "g3": 3.0, "only": 9.0}, name="a")
    b = pd.Series({"g1": 10.0, "g2": 20.0, "g3": 30.0}, name="b")
    ax, rho = glp.plot_model_agreement(a, b)
    assert rho == pytest.approx(1)
    assert len(ax.collections[0].get_offsets()) == 3


def test_constant_prediction_f1_matches_sklearn():
    labels = np.random.default_rng(1).choice(list("abcd"), 200, p=[0.5, 0.3, 0.1, 0.1])
    expected = f1_score(labels, np.full(200, "a"), average="macro")
    assert constant_prediction_macro_f1(labels) == pytest.approx(expected)
