"""Cumulative share of a patient's record sent against the number of questions asked about that patient.

Regenerate (from reports/disclosure-gateway): uv run --no-project --with matplotlib --with numpy python figures/k_curve.py
Reads data/k-curve.csv, written by scripts/review_analyses.py (LongHealth, three document orders).
"""
import csv
from collections import defaultdict
from pathlib import Path

from orx_figstyle import COLUMN, PALETTE, figure, save, use_style

HERE = Path(__file__).resolve().parent
SERIES = [("whole-record fallback", PALETTE["red"], "-", "confidence + agreement, whole-record fallback"),
          ("bounded (contrast 20%)", PALETTE["green"], "-", "bounded: contrast 20% cut, never whole")]


def main():
    use_style()
    vals = defaultdict(lambda: defaultdict(list))
    with open(HERE.parent / "data" / "k-curve.csv") as f:
        for row in csv.DictReader(f):
            vals[row["policy"]][int(row["k"])].append(100 * float(row["mean_patient_share"]))
    fig, ax = figure(width=COLUMN, ratio=0.78)
    for key, color, ls, label in SERIES:
        ks = sorted(vals[key]); lo = [min(vals[key][k]) for k in ks]; hi = [max(vals[key][k]) for k in ks]
        mid = [sum(vals[key][k]) / len(vals[key][k]) for k in ks]
        ax.fill_between(ks, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(ks, mid, color=color, ls=ls, lw=1.3, label=label)
    ax.axhline(50, color="#7F7F7F", lw=0.6, ls=":")
    ax.set_xlabel("Questions asked about the patient")
    ax.set_ylabel("Patient record sent to cloud (%)")
    ax.set_xlim(1, 20); ax.set_ylim(0, 103); ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(loc="lower right", fontsize=5.5, frameon=True, framealpha=0.9)
    print(save(fig, str(HERE / "k_curve")))


if __name__ == "__main__":
    main()
