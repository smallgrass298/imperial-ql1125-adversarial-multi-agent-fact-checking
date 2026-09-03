"""Create publication-ready figures from the frozen finalization artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import ARTIFACTS, FIGURES, TABLES


BLUE = "#2F5597"
ORANGE = "#C55A11"
GREEN = "#548235"
RED = "#A61C2F"
GREY = "#7F7F7F"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default=str(ARTIFACTS))
    parser.add_argument("--tables", default=str(TABLES))
    parser.add_argument("--figures", default=str(FIGURES))
    return parser.parse_args()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def _save(fig, root, stem):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fig.savefig(root / f"{stem}.png")
    fig.savefig(root / f"{stem}.pdf")
    plt.close(fig)


def payoff_matrix_figure(rows, output):
    p_actions = list(dict.fromkeys(row["p_action"] for row in rows))
    a_actions = list(dict.fromkeys(row["a_action"] for row in rows))
    lookup = {(row["p_action"], row["a_action"]): row for row in rows}
    specifications = (
        ("mean_proposer_utility", "Proposer utility"),
        ("mean_adversary_utility", "Adversary utility"),
        ("mean_joint_utility", "Joint utility"),
    )
    values = [
        np.array([[float(lookup[(p, a)][key]) for a in a_actions] for p in p_actions])
        for key, _ in specifications
    ]
    lower = min(float(matrix.min()) for matrix in values)
    upper = max(float(matrix.max()) for matrix in values)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5), constrained_layout=True)
    for axis, matrix, (_, title) in zip(axes, values, specifications):
        image = axis.imshow(matrix, cmap="RdYlGn", vmin=lower, vmax=upper, aspect="auto")
        axis.set_title(title)
        axis.set_xticks(range(len(a_actions)), [value.replace("A-", "") for value in a_actions], rotation=30, ha="right")
        axis.set_yticks(range(len(p_actions)), [value.replace("P-", "") for value in p_actions])
        axis.set_xlabel("A action")
        for y in range(len(p_actions)):
            for x in range(len(a_actions)):
                axis.text(x, y, f"{matrix[y, x]:.3f}", ha="center", va="center", fontsize=9)
    axes[0].set_ylabel("P action")
    fig.colorbar(image, ax=axes, shrink=.82, label="Mean linear utility")
    fig.suptitle("V15 validation: restricted empirical payoff matrix", fontweight="bold")
    _save(fig, output, "figure_payoff_matrix")


def funnel_figure(rows, output):
    labels = [row["stage"] for row in rows]
    counts = [int(row["count"]) for row in rows]
    denominators = [int(row["denominator"]) for row in rows]
    rates = [100 * count / denominator if denominator else 0 for count, denominator in zip(counts, denominators)]
    short = [
        "Candidate\nopportunity",
        "Selector chose\nbeneficial candidate",
        "Direct beneficial\nopportunity",
        "Retained after\nJudge",
        "Deployed\nbeneficial change",
    ]
    fig, axis = plt.subplots(figsize=(9.2, 4.4))
    bars = axis.bar(range(len(rows)), rates, color=[BLUE, ORANGE, BLUE, GREEN, RED], width=.68)
    axis.set_xticks(range(len(rows)), short)
    axis.set_ylabel("Share of evaluated P-contexts (%)")
    axis.set_ylim(0, max(rates + [1]) * 1.28)
    axis.set_title("Where potential improvements are lost", fontweight="bold")
    axis.grid(axis="y", alpha=.22)
    for bar, count, denominator, rate in zip(bars, counts, denominators, rates):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(rates + [1]) * .035,
                  f"{count}/{denominator}\n({rate:.1f}%)", ha="center", va="bottom", fontsize=9)
    axis.text(.01, -.28,
              "The first two bars use the 40-claim heterogeneous audit; the final three use the 58-claim V15 validation audit.",
              transform=axis.transAxes, fontsize=8.5, color=GREY)
    _save(fig, output, "figure_failure_funnel")


def candidate_quality_figure(rows, output):
    labels, beneficial, harmful, unchanged = [], [], [], []
    for row in rows:
        labels.append(row["candidate"].replace("A-", "").replace("-CHALLENGE", "\nchallenge"))
        good = int(float(row.get("beneficial", 0)))
        bad = int(float(row.get("harmful", 0)))
        valid = int(float(row.get(
            "valid_changes",
            row.get("valid", row.get("valid_candidates", good + bad + int(float(row.get("unchanged", 0))))),
        )))
        beneficial.append(good)
        harmful.append(bad)
        unchanged.append(max(0, valid - good - bad))
    total = np.maximum(1, np.array(beneficial) + np.array(harmful) + np.array(unchanged))
    good_share = 100 * np.array(beneficial) / total
    neutral_share = 100 * np.array(unchanged) / total
    bad_share = 100 * np.array(harmful) / total
    x = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(9.2, 4.4))
    axis.bar(x, good_share, color=GREEN, label="Beneficial")
    axis.bar(x, neutral_share, bottom=good_share, color="#D9D9D9", label="No task gain")
    axis.bar(x, bad_share, bottom=good_share + neutral_share, color=RED, label="Harmful")
    axis.set_xticks(x, labels)
    axis.set_ylabel("Share of protocol-valid candidates (%)")
    axis.set_ylim(0, 100)
    axis.set_title("Candidate quality by A model and challenge type", fontweight="bold")
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.13))
    axis.grid(axis="y", alpha=.2)
    _save(fig, output, "figure_candidate_quality")


def robustness_figure(summary, output):
    runs = summary["runs"]
    metrics = (
        ("delta_accuracy_vs_same_p", "Accuracy"),
        ("delta_macro_f1_vs_same_p", "Macro-F1"),
        ("delta_evidence_f1_vs_same_p", "Evidence-F1"),
        ("delta_fever_vs_same_p", "FEVER joint"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.3), sharex=True, constrained_layout=True)
    seeds = [int(row["seed"]) for row in runs]
    for axis, (key, label) in zip(axes.ravel(), metrics):
        values = [100 * float(row[key]) for row in runs]
        colors = [GREEN if float(value) > 0 else RED if float(value) < 0 else GREY for value in values]
        axis.scatter(seeds, values, c=colors, s=27, zorder=3)
        axis.axhline(0, color="black", linewidth=.8)
        axis.set_title(label)
        axis.set_ylabel("Dynamic − Same-P (pp)")
        axis.grid(alpha=.2)
    axes[-1, 0].set_xlabel("Predeclared grouped-OOF seed")
    axes[-1, 1].set_xlabel("Predeclared grouped-OOF seed")
    fig.suptitle("V15 sensitivity to grouped-fold assignment", fontweight="bold")
    _save(fig, output, "figure_seed_robustness")


def run(artifacts=ARTIFACTS, tables=TABLES, figures=FIGURES):
    artifacts, tables, figures = map(Path, (artifacts, tables, figures))
    _style()
    payoff_matrix_figure(_read_csv(tables / "validation_payoff_matrix.csv"), figures)
    funnel_figure(_read_csv(tables / "failure_funnel.csv"), figures)
    candidate_quality_figure(_read_csv(tables / "candidate_quality.csv"), figures)
    robustness_figure(_read_json(artifacts / "seed_robustness.json"), figures)
    return sorted(str(path) for path in figures.glob("figure_*.*"))


def main():
    args = parse_args()
    print(json.dumps({"created": run(args.artifacts, args.tables, args.figures)}, indent=2))


if __name__ == "__main__":
    main()
