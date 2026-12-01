"""Accuracy against leakage in the weak-reader gateway. Regenerate: python figs/extract_tradeoff.py && python figs/tradeoff.py"""
import csv
from pathlib import Path

from orx_figstyle import BASELINE, PALETTE, TEXT, figure_grid, panel_labels, save, use_style

HERE = Path(__file__).resolve().parent
STYLE = {"current": (BASELINE, "s", "Current design"), "hybrid": (PALETTE["purple"], "^", "Hybrid"),
         "lookup": (PALETTE["blue"], "o", "Lookup-only"), "generalised": (PALETTE["orange"], "D", "Lookup-only, generalised")}
QUESTIONS_REGISTRY = 78.82  # run 3657824a: name-matching registry re-identification from the questions alone


def main():
    use_style()
    rows = list(csv.DictReader(open(HERE / "tradeoff.csv")))
    fig, (a, b) = figure_grid(1, 2, width=TEXT, ratio=0.42, sharey=True)
    for ax, key in ((a, "collateral"), (b, "registry_reid")):
        for fam, (color, marker, label) in STYLE.items():
            pts = sorted(((100 * float(r[key]), 100 * float(r["sh_accuracy"]), r["budget"]) for r in rows
                          if r["family"] == fam and r[key]), key=lambda p: p[0])
            if not pts:
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(xs, ys, marker=marker, color=color, label=label, lw=1 if len(pts) > 1 else 0, ms=4)
            for x, y, budget in pts:
                if budget:
                    ax.annotate(budget, (x, y), textcoords="offset points", xytext=(4, -8), fontsize=6, color=color)
    a.set_xlabel("Collateral inference, % (lower is better)")
    b.set_xlabel("Registry re-identification, % (lower is better)")
    a.set_ylabel("Synthetic Hospital accuracy, %")
    b.axvline(QUESTIONS_REGISTRY, color=BASELINE, ls=":", lw=0.8)
    b.annotate("questions only", (QUESTIONS_REGISTRY, 66), fontsize=6, color=BASELINE, ha="right",
               xytext=(-3, 0), textcoords="offset points")
    a.legend(loc="lower right", fontsize=6, frameon=False)
    panel_labels([a, b])
    save(fig, str(HERE / "tradeoff"))


if __name__ == "__main__":
    main()
