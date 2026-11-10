"""Plot completed held-out reports. Optional dependency: matplotlib."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
chosen = json.loads((run / "frozen.json").read_text())["method"]
styles = {
    "full_note": ("Full note", "#222222", "o"),
    "pubmedbert_0.5": ("PubMedBERT 0.5", "#2563eb", "s"),
    "legacy_graph": ("Legacy graph", "#737373", "^"),
    "previous_uniform65": ("Previous KG 0.65", "#737373", "^"),
    chosen: ("Improved KG", "#00875a", "*"),
    "no_graph": ("No graph", "#9333ea", "D"),
    "lexical_only": ("CUI-free lexical/section", "#2563eb", "s"),
    "random_matched": ("Random matched", "#ea580c", "v"),
    "lead_matched": ("Lead matched", "#b7791f", "P"),
}
roles = ("confirmation",) if (run / "summary-confirmation.json").exists() else ("test", "shift")
fig, axes = plt.subplots(1, len(roles), figsize=(11.5, 4.8), sharey=True, squeeze=False)
axes = axes[0]
for ax, role in zip(axes, roles):
    summary = json.loads((run / f"summary-{role}.json").read_text())
    assert {"full_note", chosen, "no_graph"} <= set(summary), "missing evaluation methods"
    for method, (label, color, marker) in styles.items():
        if method not in summary:
            continue
        s = summary[method]["all"]
        x, y = 100 * (1-s["mean_share"]), 100 * s["delta"]["mean_diff"]
        lo, hi = 100*s["delta"]["ci_low"], 100*s["delta"]["ci_high"]
        ax.errorbar(x, y, yerr=[[max(0, y-lo)], [max(0, hi-y)]], label=label,
                    fmt=marker, color=color, markersize=12 if method == chosen else 6,
                    capsize=3, elinewidth=1.2, alpha=.95)
    ax.axhline(0, color="#999999", lw=.8)
    ax.axhline(-2, color="#dc2626", ls="--", lw=1, label="Quality margin: -2 points")
    ax.axvline(30, color="#999999", ls=":", lw=1)
    title = {"test": "Held-out test", "shift": "ID-band shift", "confirmation": "Independent confirmation"}[role]
    ax.set_title(f"{title} · n={summary[chosen]['all']['n']}")
    ax.set_xlabel("Context tokens removed (%)")
    ax.set_xlim(-3, 100)
    ax.grid(axis="y", alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("SQuAD F1 change versus full note (points)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("Clinical context reduction and answer quality", fontweight="bold", y=.99)
fig.tight_layout(rect=(0, .17, 1, .95))
output = run / "quality-vs-reduction.png"
if output.exists():
    raise FileExistsError(output)
fig.savefig(output, dpi=180, facecolor="white")
print(output)
