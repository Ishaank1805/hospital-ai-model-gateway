"""Readable fixed-budget confirmation figure; source is the saved summary."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run=Path(__file__).parent
summary=json.loads((run/"summary-confirmation.json").read_text())
chosen=json.loads((run/"frozen.json").read_text())["method"]
rows=[("full_note","Full note","#333333"),(chosen,"Mention + graph (selected)","#00875a"),
      ("no_graph","No graph","#9333ea"),("lexical_only","CUI-free lexical / section","#2563eb"),
      ("random_matched","Random matched","#ea580c"),("lead_matched","Lead matched","#9b710e")]
fig,(ax,table)=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={"width_ratios":[4,1.3]},sharey=True)
for i,(method,label,color) in enumerate(rows):
    s=summary[method]["all"];d=s["delta"];y=len(rows)-1-i
    value,lo,hi=[100*d[k] for k in ("mean_diff","ci_low","ci_high")]
    assert lo<=value<=hi
    ax.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt="*" if method==chosen else "o",
                color=color,markersize=13 if method==chosen else 6,capsize=4,elinewidth=1.7)
    table.text(.05,y,f"{s['f1']:.4f}",va="center",fontsize=10)
    table.text(.63,y,f"{100*(1-s['mean_share']):.2f}%",va="center",fontsize=10)
ax.axvline(-2,color="#c52c36",ls="--",lw=1.3,label="Preservation margin: -2 points")
ax.axvline(0,color="#999999",lw=.8)
ax.set_yticks(np.arange(len(rows)),[label for _,label,_ in rows][::-1])
ax.set_xlim(-5.8,.3);ax.set_ylim(-.6,5.9)
ax.set_xlabel("SQuAD F1 change versus full note (points)")
ax.grid(axis="x",alpha=.17);ax.spines[["top","right","left"]].set_visible(False)
ax.tick_params(axis="y",length=0)
table.text(.05,5.65,"QA F1",fontsize=10,fontweight="bold")
table.text(.63,5.65,"Removed",fontsize=10,fontweight="bold")
table.set_xlim(0,1.25);table.axis("off")
fig.suptitle("Independent confirmation · 2,000 synthetic clinical records",fontweight="bold",fontsize=13)
fig.text(.5,.025,"Paired 95% bootstrap intervals; dashed red line: -2-point margin. Aggregate criterion passed; subgroup limits remain.",ha="center",fontsize=9,color="#555555")
fig.tight_layout(rect=(0,.055,1,.95))
output=run/"confirmation-quality.png"
if output.exists():raise FileExistsError(output)
fig.savefig(output,dpi=180,facecolor="white")
print(output)
