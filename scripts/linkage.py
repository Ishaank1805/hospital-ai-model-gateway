"""Linkage risk of what the redacted cascade sends (related-work idea 1: PrivMeSA, Beyond Direct Identifiers).

Attacker: the cloud provider holds a registry of all 1,268 Synthetic Hospital patients (age, sex, primary diagnoses,
comorbidities). From the text it received about one patient, it reads the age ("NN-year-old", ±3 years), the sex
(pronoun counts) and every registry diagnosis name present, filters the registry on age and sex, and ranks the rest by
how many of those diagnoses they have (ties broken at random). We report the expected top-1 hit rate and the share of
patients whose true record ranks in the top 10. A deliberately simple string matcher: a lower bound on linkage risk.

  python scripts/linkage.py <synthetic hospital db>
Payloads: round 13 (one question per patient) and the round-12 Synthetic Hospital set under the same policy (several
questions per patient, linked by the provider), each as: everything the policy sent; and the de-identified whole record.
"""
import json, re, sqlite3, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval  # noqa: E402,F401  (puts ported modules on sys.path)
import cascade_conf as CC  # noqa: E402
import round12 as R12  # noqa: E402
import round13_eval as E13  # noqa: E402
import review_analyses as RA  # noqa: E402
import lh_common as L  # noqa: E402

TAU, R = 0.95, ROOT / "reports/draft-retrieval"


def registry(db):
    reg = {}
    for pid, age, sex, prim, com in sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute(
            "select patient_id, age, sex, primary_diagnoses, comorbidities from longitudinal_patients"):
        reg[str(pid)] = (age, sex, {d.lower() for d in json.loads(prim or "[]") + json.loads(com or "[]") if len(d) >= 6})
    return reg


def attack(text, true, reg, vocab, use_age=True, use_sex=True):
    higher, ties = ranks(text, true, reg, vocab, use_age, use_sex)
    if ties is None:
        return 1 / len(reg), 10 / len(reg)  # the attacker's filter wrongly excluded the patient: count as a blind guess
    # random tie-break: the true patient is equally likely at each rank higher+1 .. higher+ties
    return (1 / ties if higher == 0 else 0.0), max(0, min(ties, 10 - higher)) / ties


def ranks(text, true, reg, vocab, use_age=True, use_sex=True):
    """(entries scoring higher than the true patient, entries tied with it including itself); (None, None) when the
    age/sex filter excludes the true patient. higher + ties is the attacker's effective anonymity set."""
    t = text.lower()
    found = {d for d in vocab if d in t}
    ages = [int(a) for a in re.findall(r"\b(\d{1,3})-year-old", t)] if use_age else []
    she, he = len(re.findall(r"\b(she|her)\b", t)), len(re.findall(r"\b(he|his|him)\b", t))
    sex = None if not use_sex else "F" if she > 2 * he and she >= 3 else "M" if he > 2 * she and he >= 3 else None
    cand = {p: len(found & dx) for p, (age, sx, dx) in reg.items()
            if (sex is None or sx == sex) and (not ages or any(abs(a - age) <= 3 for a in ages))}
    if true not in cand:
        return None, None
    s = cand[true]
    return sum(v > s for v in cand.values()), sum(v == s for v in cand.values())


def summarise(texts, reg, vocab, **kw):
    res = [attack(t, p, reg, vocab, **kw) if t.strip() else (1 / len(reg), 10 / len(reg)) for p, t in texts.items()]
    return {"patients": len(res), "expected_top1": sum(a for a, _ in res) / len(res), "share_top10": sum(b for _, b in res) / len(res),
            "chance_top1": 1 / len(reg)}


if __name__ == "__main__":
    db = sys.argv[1]
    reg = registry(db)
    vocab = set().union(*(dx for *_, dx in reg.values()))
    out = {}
    # round 13
    sent, whole = defaultdict(str), {}
    for r in E13.build_rows(R / "round13", db):
        it, red = r["item"], R12.redactor(r["item"], None)
        whole[r["pid"]] = red(it["documents"])
        if r["conf"] < TAU:
            sent[r["pid"]] += "\n" + red(it["question"] + "\n" + it["options"]) + "\n" + red(r["gate"])
            if r["L"] != r["Gred"]:
                sent[r["pid"]] += "\n" + whole[r["pid"]]
    texts = {p: sent.get(p, "") for p in whole}
    out["round 13, policy (one question per patient)"] = summarise(texts, reg, vocab)
    out["round 13, de-identified whole record"] = summarise(whole, reg, vocab)
    # round-12 Synthetic Hospital set, several questions per patient, linked
    _, sets = RA.load_sets(db)
    new = CC.rd(R / "round12/cloud.jsonl")
    sent, whole = defaultdict(str), {}
    for r in RA.build_rows(*sets["Synthetic Hospital round 10"]):
        it, red = r["item"], R12.redactor(r["item"], None)
        whole[r["pid"]] = red(it["documents"])
        if r["conf"] >= TAU:
            continue
        sent[r["pid"]] += "\n" + red(it["question"] + "\n" + it["options"]) + "\n" + red("\n".join(r["cut"][0.05]))
        if r["L"] != L.choice(new[f"{it['id']}|C-gate-red"]["text"]):
            sent[r["pid"]] += "\n" + whole[r["pid"]]
    out["round-12 SH set, policy (linked across questions)"] = summarise({p: sent.get(p, "") for p in whole}, reg, vocab)
    out["round-12 SH set, de-identified whole record"] = summarise(whole, reg, vocab)
    for k, v in out.items():
        print(f"{k}: {json.dumps({a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})}")
    (R / "linkage.json").write_text(json.dumps(out, indent=1))
