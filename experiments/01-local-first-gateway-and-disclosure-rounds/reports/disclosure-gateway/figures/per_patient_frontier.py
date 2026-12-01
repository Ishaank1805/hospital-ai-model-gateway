"""Accuracy against per-patient disclosure for every gateway policy.

Regenerate: uv run --no-project --with matplotlib --with numpy python figures/per_patient_frontier.py
(from the disclosure-gateway folder). Reads data/per-patient-disclosure.json, written by scripts/per_patient.py.
"""
import json
from pathlib import Path

from orx_figstyle import PALETTE, TEXT, figure_grid, panel_labels, pareto_front, save, use_style

HERE = Path(__file__).resolve().parent
GREY = "#7F7F7F"  # neutral for dominated points; the style palette has no grey
DATA = HERE.parent / "data" / "per-patient-disclosure.json"
ROUND8 = HERE.parent / "data" / "round8-eval.json"  # bounded contrast escalation (round 8), never sends a whole record
PANELS = [("LongHealth", "LongHealth", "LongHealth (20 questions per patient)"),
          ("SyntheticHospital-r6-fresh", "SyntheticHospital-r6", "Synthetic Hospital, fresh (1.5 per patient)")]


def main():
    use_style()
    data, r8 = json.loads(DATA.read_text()), json.loads(ROUND8.read_text())
    fig, axes = figure_grid(1, 2, width=TEXT, ratio=0.55, sharey=True)
    for ax, (key, key8, name) in zip(axes, PANELS):
        res = data[key]
        for k in ("escalate to contrast 10%", "escalate to contrast 20%"):
            v = r8[key8]["policies"][k]
            res[f"round 8: {k}"] = v
        xs = [100 * v["patient_share_mean"] for v in res.values()]
        ys = [100 * v["accuracy"] for v in res.values()]
        ax.scatter(xs, ys, s=12, color=GREY, alpha=0.55, zorder=2, label="bounded or budgeted")
        front = pareto_front(xs, ys)
        ax.plot([xs[i] for i in front], [ys[i] for i in front], color=PALETTE["blue"], lw=1.2, zorder=3, label="frontier (guide)")
        for k, color, marker, lab in (("local only", "black", "s", "local only"),
                                      ("cloud whole record", "black", "^", "cloud reads all"),
                                      ("policy, escalate to whole", PALETTE["red"], "o", "confidence + agreement, escalate to whole")):
            v = res[k]
            ax.scatter([100 * v["patient_share_mean"]], [100 * v["accuracy"]], s=30, color=color, marker=marker, zorder=4, label=lab)
        for k in ("escalate to contrast 10%", "escalate to contrast 20%"):
            v = r8[key8]["policies"][k]
            ax.scatter([100 * v["patient_share_mean"]], [100 * v["accuracy"]], s=46, color=PALETTE["green"], marker="*", zorder=5,
                       label="contrast escalation (never whole)" if k.endswith("20%") else None)
        v = res["policy, escalate to whole"]  # the same policy measured per question instead of per patient
        ax.scatter([100 * v["words_per_question"]], [100 * v["accuracy"]], s=30, facecolors="none", edgecolors=PALETTE["red"],
                   marker="o", zorder=4, label="same, counted per question")
        ax.annotate("", xy=(100 * v["patient_share_mean"], 100 * v["accuracy"]), xytext=(100 * v["words_per_question"], 100 * v["accuracy"]),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=0.8))
        ax.set_xlabel("Patient record sent to cloud (%) ←better")
        ax.set_xlim(-4, 104)
        ax.text(0.97, 0.03, name, transform=ax.transAxes, fontsize=6, color=GREY, ha="right", va="bottom")
    axes[0].set_ylabel("Accuracy (%) better→")
    panel_labels(axes)
    axes[1].legend(loc="center right", frameon=True, framealpha=0.9, fontsize=5.5, borderpad=0.4, handlelength=1.2)
    print(save(fig, str(HERE / "per_patient_frontier")))


if __name__ == "__main__":
    main()
