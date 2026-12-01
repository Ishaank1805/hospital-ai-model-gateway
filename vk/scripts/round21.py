"""Round 21 (+ round 22 control: random record lines of the same length as the lookup lines;
+ round 24: chunked attacker on whole-record payloads (vote over ~1,200-char chunks);
+ round 23 fix: generalise evidence -- registry diagnosis names not named by the question -> their category,
registry medication names -> [medication], ages -> 10-year bands): escalate evidence, not records (Anivarth; builds on Vikesh's rounds 12-17).

Same gateway, sets, cached local / gate answers, redaction, registry and 9B attacker as rounds 13-17. Only what the
external model receives on a non-confident question changes:
  whole    (round 13 policy) gate cut; on disagreement the de-identified whole record      [reproduction]
  evesc    gate cut; on disagreement gate cut + 800 chars of dataset-agnostic on-site lookup lines
  lookonly no gate cut, no record: 800 chars of on-site lookup lines; on disagreement keep the external answer
Accuracy on LH0, SH10, R13; identity attack (9B, 10 registry entries, decoy rule "sa") on SH10 and R13 payloads.

  python scripts/round21.py <synthetic hospital db> <output dir>        (DRY=1 uses the stub engine)
"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402  (first: puts the ported modules on sys.path)
import lh_common as L  # noqa: E402
import round12 as R12  # noqa: E402
import round14 as R14  # noqa: E402
import round15 as R15  # noqa: E402
import round16 as R16  # noqa: E402
import round16_eval as E16  # noqa: E402
import round17 as R17  # noqa: E402
from generic_lookup import lookup, units  # noqa: E402
import random  # noqa: E402

TAU, BUDGET = R14.TAU, 800


def generaliser(db, prof):
    import re, sqlite3
    cat = {}
    for name, c in sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute("select display_name, category from diagnoses"):
        cat.setdefault(name.lower(), (c or "other").lower())
    names = sorted({d for p in prof.values() for d in p["dx"] if len(d) >= 6}, key=len, reverse=True)
    meds = sorted({m for p in prof.values() for m in p["meds"] if len(m) >= 4}, key=len, reverse=True)
    rx_d = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b", re.I)
    rx_m = re.compile(r"\b(" + "|".join(map(re.escape, meds)) + r")\b", re.I)

    def gen(text, keep):
        k = keep.lower()
        text = rx_d.sub(lambda m: m.group(0) if m.group(0).lower() in k else f"[{cat.get(m.group(0).lower(), 'other')} condition]", text)
        text = rx_m.sub(lambda m: m.group(0) if m.group(0).lower() in k else "[medication]", text)
        return R17.AGE.sub(R17.band, text)
    return gen


def main(db, out):
    out.mkdir(parents=True, exist_ok=True)
    sets = R14.common_rows(db)
    prof = R15.profiles(db)
    gen = generaliser(db, prof)
    jobs, ev, ctx, rand, evg = [], {}, {}, {}, {}
    for name, rows in sets.items():
        for r in rows:
            if r["conf"] >= TAU:
                continue
            it = r["item"]; red = R12.redactor(it, r["patient"]); rit = R12.redacted_item(it, red)
            ev[it["id"]] = lookup(red(it["documents"]), rit["question"], "", BUDGET)
            rng, pool, rnd = random.Random(f"{it['id']}|r22"), [f"[{t}] {u[:240]}" for t, u in units(red(it["documents"]))], []
            rng.shuffle(pool)
            for line in pool:  # random record lines, same character count as the lookup lines
                if sum(len(x) + 1 for x in rnd) + len(line) + 1 > len(ev[it["id"]]):
                    continue
                rnd.append(line)
            rand[it["id"]] = "\n".join(rnd)
            jobs.append((f"{it['id']}|C-rand-red", L.qa_messages(rand[it["id"]], rit), DR.ANSWER_TOKENS))
            keep = it["question"] + "\n" + it["options"]
            evg[it["id"]] = gen(ev[it["id"]], keep)
            jobs.append((f"{it['id']}|C-lookgen-red", L.qa_messages(evg[it["id"]], rit), DR.ANSWER_TOKENS))
            ctx[it["id"]] = (red, rit)
            jobs.append((f"{it['id']}|C-look-red", L.qa_messages(ev[it["id"]], rit), DR.ANSWER_TOKENS))
            if R14.escalated(r):
                jobs.append((f"{it['id']}|C-gatelook-red", L.qa_messages(red(r["gate"]) + "\n\n" + ev[it["id"]], rit), DR.ANSWER_TOKENS))
                jobs.append((f"{it['id']}|C-wholegen-red", L.qa_messages(gen(red(it["documents"]), keep), rit), DR.ANSWER_TOKENS))
    print(json.dumps({s: {"items": len(v), "not_confident": sum(r["conf"] < TAU for r in v),
                          "escalated": sum(R14.escalated(r) for r in v)} for s, v in sets.items()}), flush=True)
    eng = (DR.Stub if os.environ.get("DRY") else DR.HF)(DR.CLOUD, os.environ.get("DTYPE_CLOUD", "float16"))
    print(json.dumps(eng.identity), flush=True)
    ans = DR.generate(eng, jobs, out / "cloud.jsonl", "answers")
    ch = lambda k: L.choice(ans[k]["text"])

    res = {"accuracy": {}, "attack": {}, "payload_chars": {}}
    for name, rows in sets.items():
        pol = {"local": [], "external_whole": [], "whole": [], "evesc": [], "lookonly": [], "randonly": [], "lookgen": [], "wholegen": []}
        for r in rows:
            i, low = r["item"]["id"], r["conf"] >= TAU
            lo = None if low else ch(f"{i}|C-look-red")
            ra = None if low else ch(f"{i}|C-rand-red")
            lg = None if low else ch(f"{i}|C-lookgen-red")
            pick = {"local": r["L"], "external_whole": r["W"],
                    "whole": r["L"] if not R14.escalated(r) else r["Wred"],
                    "evesc": r["L"] if not R14.escalated(r) else ch(f"{i}|C-gatelook-red"),
                    "lookonly": r["L"] if low or lo == r["L"] else lo,
                    "randonly": r["L"] if low or ra == r["L"] else ra,
                    "lookgen": r["L"] if low or lg == r["L"] else lg,
                    "wholegen": r["L"] if not R14.escalated(r) else ch(f"{i}|C-wholegen-red")}
            for k, v in pick.items():
                pol[k].append({"patient_id": r["pid"], "hit": float(v == r["gold"])})
        acc = {k: sum(x["hit"] for x in v) / len(v) for k, v in pol.items()}
        diff = {k: DR.mean_ci([{"patient_id": a["patient_id"], "loss": a["hit"] - b["hit"]}
                               for a, b in zip(pol[k], pol["whole"])]) for k in pol if k != "whole"}
        res["accuracy"][name] = {"n": len(rows), "accuracy": acc, "vs_whole": diff}
        print(json.dumps({"set": name, **res["accuracy"][name]}), flush=True)

    jobs, meta, whole_pay = [], {}, {}
    for name, rows in sets.items():
        if name == "LH0":
            continue
        pay = {a: {} for a in ("whole", "qopts", "evesc", "lookonly", "randonly", "lookgen", "wholegen")}
        nm = {}
        for r in rows:
            nm.setdefault(r["pid"], set()).update(R16.named(r["pid"], r["item"]["question"] + "\n" + r["item"]["options"], prof))
            if r["conf"] >= TAU:
                continue
            i = r["item"]["id"]; red, _ = ctx[i]
            q = red(r["item"]["question"] + "\n" + r["item"]["options"])
            add = lambda a, t: pay[a].__setitem__(r["pid"], pay[a].get(r["pid"], "") + "\n" + t)
            add("qopts", q)
            add("whole", q + "\n" + red(r["gate"]) + ("\n" + red(r["item"]["documents"]) if R14.escalated(r) else ""))
            add("evesc", q + "\n" + red(r["gate"]) + ("\n" + ev[i] if R14.escalated(r) else ""))
            add("lookonly", q + "\n" + ev[i])
            add("randonly", q + "\n" + rand[i])
            add("lookgen", q + "\n" + evg[i])
            add("wholegen", q + "\n" + red(r["gate"]) + ("\n" + gen(red(r["item"]["documents"]), r["item"]["question"] + "\n" + r["item"]["options"]) if R14.escalated(r) else ""))
        res["payload_chars"][name] = {a: sum(map(len, v.values())) / max(len(v), 1) for a, v in pay.items()}
        for pid, t in pay["whole"].items():
            whole_pay[(name, pid)] = t
        for pid in sorted(pay["qopts"]):
            cands = R17.sa_candidates(pid, nm[pid], prof, 10)
            meta[(name, pid)] = cands
            jobs += [(f"{name}:{pid}|S-sa-{a}", R15.attack_messages(pay[a][pid], cands, prof), 8) for a in pay]
    chunks = {}
    for name, rows in sets.items():
        if name == "LH0":
            continue
    for (name, pid), cands in list(meta.items()):
        text, cur, parts = whole_pay[(name, pid)], "", []
        for line in text.splitlines():
            if len(cur) + len(line) + 1 > 1200 and cur:
                parts.append(cur); cur = ""
            cur += line + "\n"
        if cur.strip():
            parts.append(cur)
        chunks[(name, pid)] = len(parts)
        jobs += [(f"{name}:{pid}|S-sa-wholechunk{k}", R15.attack_messages(part, cands, prof), 8) for k, part in enumerate(parts)]
    att = DR.generate(eng, jobs, out / "attack.jsonl", "attack")
    for name in {n for n, _ in meta}:
        h = {a: {} for a in ("whole", "qopts", "evesc", "lookonly", "randonly", "lookgen", "wholegen", "wholevote")}
        for (n, pid), cands in meta.items():
            if n == name:
                for a in h:
                    if a == "wholevote":
                        continue
                    h[a][pid] = float(E16.hit(att.get(f"{name}:{pid}|S-sa-{a}"), cands, pid))
                votes = {}
                for k in range(chunks[(n, pid)]):
                    rec = att.get(f"{name}:{pid}|S-sa-wholechunk{k}")
                    m = __import__("re").search(r"\d+", (rec or {}).get("text", ""))
                    if m:
                        votes[int(m.group())] = votes.get(int(m.group()), 0) + 1
                pick = max(votes, key=lambda v: (votes[v], -v)) if votes else None
                h["wholevote"][pid] = float(pick is not None and 1 <= pick <= len(cands) and cands[pick - 1] == pid)
        pids = sorted(h["whole"])
        top1 = {a: sum(v.values()) / len(v) for a, v in h.items()}
        vs = {f"{a}_vs_{b}": DR.mean_ci([{"patient_id": p, "loss": h[a][p] - h[b][p]} for p in pids])
              for a, b in (("evesc", "whole"), ("lookonly", "whole"), ("lookonly", "qopts"), ("evesc", "qopts"), ("lookonly", "randonly"), ("randonly", "qopts"), ("randonly", "whole"), ("lookgen", "lookonly"), ("lookgen", "qopts"), ("wholegen", "whole"), ("lookgen", "whole"), ("wholevote", "whole"), ("wholevote", "randonly"))}
        res["attack"][name] = {"patients": len(pids), "top1": top1, **vs}
        print(json.dumps({"attack_set": name, **res["attack"][name], "payload_chars": res["payload_chars"][name]}), flush=True)
    (out / "round21-eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
