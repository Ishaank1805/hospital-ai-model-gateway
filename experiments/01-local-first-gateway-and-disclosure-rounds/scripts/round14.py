"""Round 14: what to send when the cascade escalates (docs/prereg_draft_retrieval.md, "Round 14").

Sets: LongHealth order 0 and the round-10 Synthetic Hospital set (round-12 cloud answers), and round 13. For each
escalated question (local confidence < 0.95 and local != cloud on the redacted 5% cut) the cloud 9B answers the
redacted draft-conditioned cut at 25% and 50% (query = question + local draft; no option text): keys
`{id}|C-d25-red`, `{id}|C-d50-red`. SHARD="k/n" handles every n-th job; a pass without SHARD merges.
"""
import json
from pathlib import Path

import draft_retrieval as DR  # first: it puts the ported LongHealth modules on sys.path
import cascade_conf as CC
import lh_common as L
import round8 as R8
import round12 as R12

TAU, SHARES = 0.95, (0.25, 0.5)
R = Path(__file__).resolve().parents[1] / "reports/draft-retrieval"


def common_rows(db):
    """{set name: [row]}; row: pid, item, gold, L, conf, Gred, Wred, W, gate (unredacted 5% cut text), draft, patient
    (LongHealth name and birth date for the redactor; None for Synthetic Hospital)."""
    import review_analyses as RA, round13_eval as E13
    new = CC.rd(R / "round12/cloud.jsonl")
    ch = lambda k: L.choice(new[k]["text"])
    bench, sets = RA.load_sets(db)
    out = {}
    for name, short in (("LongHealth order 0", "LH0"), ("Synthetic Hospital round 10", "SH10")):
        dr = sets[name][4]
        out[short] = [{"pid": r["pid"], "item": r["item"], "gold": r["gold"], "L": r["L"], "conf": r["conf"], "W": r["W"],
                       "Gred": ch(f"{r['item']['id']}|C-gate-red"), "Wred": ch(f"{r['item']['id']}|C-whole-red"),
                       "gate": "\n".join(r["cut"][0.05]), "draft": dr[r["item"]["id"]]["text"],
                       "patient": bench[r["pid"]] if short == "LH0" else None}
                      for r in RA.build_rows(*sets[name])]
    loc = CC.rd(R / "round13/local.jsonl")
    out["R13"] = [{**{k: r[k] for k in ("pid", "item", "gold", "L", "conf", "W", "Gred", "Wred", "gate")},
                   "draft": loc[f"{r['item']['id']}|draft"]["text"], "patient": None} for r in E13.build_rows(R / "round13", db)]
    return out


def escalated(r):
    return r["conf"] < TAU and r["L"] != r["Gred"]


def run(db, out, Engine):
    shard = DR.os.environ.get("SHARD")
    if not shard:
        done = {}
        for f in sorted(out.glob("cloud-shard*.jsonl")):
            done |= {r["key"]: r for r in map(json.loads, f.read_text().splitlines())}
        (out / "cloud.jsonl").write_text("".join(json.dumps(v) + "\n" for v in done.values()))
        print(f"round 14: merged {len(done)} answers", flush=True)
        return
    k, n = map(int, shard.split("/"))
    jobs = []
    for name, rows in common_rows(db).items():
        esc = [r for r in rows if escalated(r)]
        print(f"{name}: {len(esc)} escalated of {len(rows)}", flush=True)
        for r in esc:
            it = r["item"]
            red = R12.redactor(it, r["patient"])
            rit = R12.redacted_item(it, red)
            for s, text in R8.cuts(it, it["question"] + "\n" + r["draft"], SHARES).items():
                jobs.append((f"{it['id']}|C-d{round(s * 100)}-red", L.qa_messages(red(text), rit), DR.ANSWER_TOKENS))
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    DR.generate(cloud, jobs[k::n], out / f"cloud-shard{k}.jsonl", "cloud")
    print("round 14 shard done", flush=True)

