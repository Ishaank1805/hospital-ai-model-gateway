"""Linkage-aware gating (offline, existing answers). Before each cloud call the gateway runs scripts/linkage.py's
registry attack on everything it would have sent about this patient so far plus the new payload; if the attack would
rank the true patient first with probability >= THETA, the call is not made and the local answer stands.

Per question (patient order): confident -> local. Else payload 1 = redacted question + options + 5% cut; if unsafe ->
local. If sent and local == cloud -> local. Else payload 2 = redacted fallback (whole record, or the round-14 50% cut);
if unsafe -> local, else the cloud's fallback answer.

  python scripts/linkage_gate.py <synthetic hospital db>
"""
import json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402
import cascade_conf as CC  # noqa: E402
import lh_common as L  # noqa: E402
import linkage as LK  # noqa: E402
import round8 as R8  # noqa: E402
import round12 as R12  # noqa: E402
import round14 as R14  # noqa: E402

THETAS = (1.0, 0.5, 0.2, 0.1, 0.05)  # 1.0 = no gate (every call allowed)


def simulate(rows, fallback, theta, reg, vocab, d50):
    sent, ans, calls, blocked = defaultdict(str), {}, 0, 0
    risk = lambda pid, text: LK.attack(text, pid, reg, vocab)[0]
    for r in rows:
        it, pid = r["item"], r["pid"]
        a = r["L"]
        if r["conf"] < R14.TAU:
            red = R12.redactor(it, None)
            p1 = "\n" + red(it["question"] + "\n" + it["options"]) + "\n" + red(r["gate"])
            if theta < 1.0 and risk(pid, sent[pid] + p1) >= theta:
                blocked += 1
            else:
                sent[pid] += p1; calls += 1
                if r["L"] != r["Gred"]:
                    body = it["documents"] if fallback == "whole" else R8.cuts(it, it["question"] + "\n" + r["draft"], (0.5,))[0.5]
                    p2 = "\n" + red(body)
                    if theta < 1.0 and risk(pid, sent[pid] + p2) >= theta:
                        blocked += 1
                    else:
                        sent[pid] += p2; calls += 1
                        a = r["Wred"] if fallback == "whole" else d50(r)
        ans[it["id"]] = a
    texts = {r["pid"]: sent.get(r["pid"], "") for r in rows}
    return ans, LK.summarise(texts, reg, vocab), calls, blocked, texts


if __name__ == "__main__":
    db = sys.argv[1]
    reg = LK.registry(db)
    vocab = set().union(*(dx for *_, dx in reg.values()))
    new = CC.rd(ROOT / "reports/draft-retrieval/round14/cloud.jsonl")
    d50 = lambda r: L.choice(new[f"{r['item']['id']}|C-d50-red"]["text"])
    out = {}
    for name, rows in R14.common_rows(db).items():
        if name == "LH0":
            continue
        base = {r["item"]["id"]: (r["L"] if r["conf"] >= R14.TAU or r["L"] == r["Gred"] else r["Wred"]) for r in rows}
        for fb in ("whole", "d50"):
            for th in THETAS:
                ans, link, calls, blocked, _ = simulate(rows, fb, th, reg, vocab, d50)
                ok = lambda a: [{"patient_id": r["pid"], "loss": float(a(r) == r["gold"])} for r in rows]
                diff = lambda f, g: DR.mean_ci([{"patient_id": r["pid"], "loss": float(f(r) == r["gold"]) - float(g(r) == r["gold"])} for r in rows])
                e = {"accuracy": sum(ans[r["item"]["id"]] == r["gold"] for r in rows) / len(rows),
                     "minus_ungated_whole": diff(lambda r: ans[r["item"]["id"]], lambda r: base[r["item"]["id"]]),
                     "minus_local": diff(lambda r: ans[r["item"]["id"]], lambda r: r["L"]),
                     "calls": calls, "blocked": blocked, "linkage_top1": link["expected_top1"], "linkage_top10": link["share_top10"]}
                out[f"{name} | {fb} fallback | theta {th}"] = e
                print(f"{name:4} {fb:5} θ={th:<4} acc {e['accuracy']:.3f}  vs ungated {e['minus_ungated_whole'][0]:+.4f} "
                      f"[{e['minus_ungated_whole'][1]:+.4f}, {e['minus_ungated_whole'][2]:+.4f}]  vs local {e['minus_local'][0]:+.4f} "
                      f"[{e['minus_local'][1]:+.4f}, {e['minus_local'][2]:+.4f}]  calls {calls} blocked {blocked}  "
                      f"link top1 {link['expected_top1']:.3f} top10 {link['share_top10']:.3f}", flush=True)
    (ROOT / "reports/draft-retrieval/linkage-gate.json").write_text(json.dumps(out, indent=1))
