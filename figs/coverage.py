"""Share of a LongHealth patient's clinical words sent to the cloud after k questions, over 50 seeded question orders.
Regenerate: uv run --no-project --with matplotlib --with numpy python figs/coverage.py
Data: figs/coverage.json (its "_source" names the committed result files both curves come from).
"""
import json
from pathlib import Path

from orx_figstyle import BASELINE, PALETTE, figure, label_ends, save, use_style

HERE = Path(__file__).resolve().parent
ACL_COLUMN = 3.03  # ACL two-column width (7.7 cm)


def main():
    use_style()
    d = json.loads((HERE / "coverage.json").read_text())
    fig, ax = figure(width=ACL_COLUMN, ratio=0.82)
    lines, names = [], []
    for key, color, name in (("repaired (de-identified whole fallback)", PALETTE["red"], "cascade, whole fallback"),
                             ("50% fallback (round 14)", PALETTE["orange"], "cascade, 50% fallback")):
        pts = {int(k.split("_")[-1]): v for k, v in d["ours"][key].items()}
        ks = sorted(pts)
        ax.fill_between(ks, [100 * pts[k][1] for k in ks], [100 * pts[k][2] for k in ks], color=color, alpha=0.18, lw=0)
        (ln,) = ax.plot(ks, [100 * pts[k][0] for k in ks], color=color, lw=1.3, marker="o", ms=2.2)
        lines.append(ln); names.append(name)
    for key, color, name in (("cut0.3", PALETTE["blue"], "30% cut"), ("cut0.1", PALETTE["cyan"], "10% cut"),
                             ("evidence1", BASELINE, "gold evidence ±1")):
        c = d["teammate"][key]
        ks = list(range(1, len(c["curve"]) + 1))
        (ln,) = ax.plot(ks, [100 * v for v in c["curve"]], color=color, lw=1.1, ls="--" if key == "evidence1" else "-")
        for k, w in c["words"].items():
            ax.plot([int(k)] * 2, [100 * w["ci"][0], 100 * w["ci"][1]], color=color, lw=0.9)
        lines.append(ln); names.append(name)
    ax.set_xlabel("Questions asked about the patient")
    ax.set_ylabel("Clinical words sent (%)")
    ax.set_xlim(1, 20); ax.set_ylim(0, 103); ax.set_xticks([1, 5, 10, 15, 20])
    label_ends(ax, lines, names, fontsize=5.5)
    print(save(fig, str(HERE / "coverage")))


if __name__ == "__main__":
    main()
