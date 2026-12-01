"""CPU analyses required by the second external review (reports/disclosure-gateway/REVIEW-2.md, R1, R3, R5).

R1  per-patient accounting of every policy, 50 seeded question orders per patient: share of the patient's record
    sentences sent after k questions (patient-bootstrap intervals), share of patients whose whole record is sent,
    question index of the first whole-record call.
R3  anonymity sets: per Synthetic Hospital patient, the number of registry entries consistent with the diagnosis
    names, sex and age found in what was sent (per call and linked); string attack under weaker registries.
R5  label audit: for "first documented" items (round-13 cc-dx, round-10-set date), the encounter where the diagnosis
    name first appears verbatim vs the ground truth's first encounter; accuracy on the clean subset.

  python scripts/review2_cpu.py <synthetic hospital db> [R1 R3 R5 R1w R3k]   -> reports/draft-retrieval/review2-cpu.json\n  (named parts are recomputed; with none, only parts missing from the file)
"""
import json, os, random, re, sqlite3, statistics as st, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402
import cascade_conf as CC  # noqa: E402
import deleg_common as DC  # noqa: E402
import lh_common as L  # noqa: E402
import linkage as LK  # noqa: E402
import review_analyses as RA  # noqa: E402
import round2 as R2  # noqa: E402
import round14 as R14  # noqa: E402
import round15 as R15  # noqa: E402

R = ROOT / "reports/draft-retrieval"
ORDERS, BOOT, KS = 50, 2000, (1, 3, 5, 10, 20)


def sentence_sets(r):
    doc = r["item"]["documents"]
    sents = L.C.split_sentences(doc)
    order = R2.bm25_order(doc, r["item"]["question"] + "\n" + r["draft"])[1]
    units = R2.context_units(doc, sents)
    pick = lambda s: {sents[j][2].strip() for j in R2.fill(sents, order, s, units)}
    return {"all": {t.strip() for _, _, t in sents}, "gate": pick(0.05), "d50": pick(0.5)}


def accounting(rows, policies, seed=0):
    """policies: {name: f(row) -> (sentence set sent, whole record sent?)}. Rows need pid and S (sentence_sets)."""
    by = defaultdict(list)
    for r in rows:
        by[r["pid"]].append(r)
    out = {}
    for name, f in policies.items():
        curves, first_whole, whole_pat = {}, [], 0
        for pid, rs in by.items():
            n_all = len(rs[0]["S"]["all"])
            sent = [f(r) for r in rs]
            whole_pat += any(w for _, w in sent)
            acc = defaultdict(list)
            for o in range(ORDERS):
                idx = list(range(len(rs)))
                random.Random(f"{seed}|{pid}|{o}").shuffle(idx)
                U = set()
                for k, i in enumerate(idx, 1):
                    U |= sent[i][0]
                    acc[k].append(len(U) / n_all)
                fw = next((k for k, i in enumerate(idx, 1) if sent[i][1]), None)
                if fw:
                    first_whole.append(fw)
            curves[pid] = {k: st.mean(v) for k, v in acc.items()}
        res = {"patients": len(by), "patients_whole_record_sent": whole_pat / len(by),
               "median_first_whole_k": st.median(first_whole) if first_whole else None}
        for k in KS:
            vals = [c[k] for c in curves.values() if k in c]
            if len(vals) < len(curves) * 0.9:
                continue
            rng = random.Random(seed)
            boots = sorted(st.mean(rng.choices(vals, k=len(vals))) for _ in range(BOOT))
            res[f"share_after_{k}"] = [st.mean(vals), boots[int(0.025 * BOOT)], boots[int(0.975 * BOOT) - 1]]
        res["share_final"] = st.mean(c[max(c)] for c in curves.values())
        out[name] = res
    return out


def r1(db):
    sets = R14.common_rows(db)
    lh, sh10, r13 = sets["LH0"], sets["SH10"], sets["R13"]
    d50 = CC.rd(R / "round14/cloud.jsonl")
    r15 = CC.rd(R / "round15/cloud.jsonl")
    for rows in (lh, sh10, r13):
        for r in rows:
            r["S"] = sentence_sets(r)
    tau = R14.TAU
    pol = {
        "repaired (de-identified whole fallback)": lambda r: (set(), False) if r["conf"] >= tau else
            ((r["S"]["gate"], False) if r["L"] == r["Gred"] else (r["S"]["all"], True)),
        "50% fallback (round 14)": lambda r: (set(), False) if r["conf"] >= tau else
            ((r["S"]["gate"], False) if r["L"] == r["Gred"] else (r["S"]["gate"] | r["S"]["d50"], False)),
    }
    out = {"LongHealth order 0": accounting(lh, pol)}
    masked = {"masked (round 15)": lambda r: (set(), False) if r["conf"] >= tau else
              ((r["S"]["gate"], False) if r["L"] == L.choice(r15[f"{r['item']['id']}|C-gate-mask"]["text"]) else (r["S"]["all"], True))}
    out["Synthetic Hospital round-10 set"] = accounting(sh10, pol | masked)
    out["Round 13 (one question per patient)"] = accounting(r13, pol | masked)
    # the paper's earlier policies on LongHealth, same orders (unredacted; review_analyses rows)
    _, s = RA.load_sets(db)
    rows = RA.build_rows(*s["LongHealth order 0"])
    for r in rows:
        r["S"] = {"all": r["all"]}
    old = {k: (lambda r, f=f: (lambda a: (a[1], a[1] == r["all"]))(f(r))) for k, f in RA.POLICIES.items() if k != "local only"}
    out["LongHealth order 0, earlier policies"] = accounting(rows, old)
    assert len(d50) > 0
    return out


def anonymity(found, sex, ages, reg):
    return sum(1 for age, sx, dx in reg.values()
               if found <= dx and (sex is None or sx == sex) and (not ages or any(abs(a - age) <= 3 for a in ages)))


def signals(text, vocab):
    t = text.lower()
    she, he = len(re.findall(r"\b(she|her)\b", t)), len(re.findall(r"\b(he|his|him)\b", t))
    sex = "F" if she > 2 * he and she >= 3 else "M" if he > 2 * she and he >= 3 else None
    return {d for d in vocab if d in t}, sex, [int(a) for a in re.findall(r"\b(\d{1,3})-year-old", t)]


def r3(db):
    reg = LK.registry(db)
    vocab = set().union(*(dx for *_, dx in reg.values()))
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    cat = {n.lower(): c for n, c in con.execute("select display_name, category from diagnoses")}
    prim = {str(p): {d.lower() for d in json.loads(x or "[]") if len(d) >= 6}
            for p, x in con.execute("select patient_id, primary_diagnoses from longitudinal_patients")}
    rng = random.Random(20261120)
    half = {p: (a, s, {d for d in dx if rng.random() < 0.5}) for p, (a, s, dx) in reg.items()}
    weaker = {"full registry": reg,
              "primary diagnoses only": {p: (a, s, prim[p]) for p, (a, s, _) in reg.items()},
              "each diagnosis kept with p = 0.5": half}
    c15 = CC.rd(R / "round15/cloud.jsonl")
    prof = R15.profiles(db); mask = R15.masker(prof)
    out = {}
    for name, rows in ((k, v) for k, v in R14.common_rows(db).items() if k != "LH0"):
        ma = {r["item"]["id"]: (L.choice(c15[f"{r['item']['id']}|C-gate-mask"]["text"]), None) for r in rows if r["conf"] < R14.TAU}
        plain, msk, qonly = R15.payloads(rows, mask, ma)
        pids = sorted({r["pid"] for r in rows})
        res = {}
        for kind, texts in (("plain", plain), ("masked", msk), ("question+options", qonly)):
            ks, own = [], 0
            for p in pids:
                if not texts.get(p, "").strip():
                    ks.append(len(reg)); own += 1
                    continue
                f, sx, ag = signals(texts[p], vocab)
                own += f <= reg[p][2]
                ks.append(anonymity(f, sx, ag, reg))
            r = {"median_k": st.median(ks), "share_k1": sum(k == 1 for k in ks) / len(ks),
                 "share_k_le_10": sum(k <= 10 for k in ks) / len(ks), "true_patient_consistent": own / len(pids)}
            for wn, wr in weaker.items():
                r[f"string_top1, {wn}"] = LK.summarise({p: texts.get(p, "") for p in pids}, wr, vocab)["expected_top1"]
            # category-level registry: the attacker knows each patient's diagnosis categories, not names
            hits = []
            for p in pids:
                if not texts.get(p, "").strip():
                    hits.append(1 / len(reg)); continue
                f, sx, ag = signals(texts[p], vocab)
                fc = {cat.get(d, d) for d in f}
                sc = {q: len(fc & {cat.get(d, d) for d in dx}) for q, (a, s_, dx) in reg.items()
                      if (sx is None or s_ == sx) and (not ag or any(abs(x - a) <= 3 for x in ag))}
                if p not in sc:
                    hits.append(1 / len(reg)); continue
                hi, ti = sum(v > sc[p] for v in sc.values()), sum(v == sc[p] for v in sc.values())
                hits.append(1 / ti if hi == 0 else 0.0)
            r["string_top1, categories only"] = st.mean(hits)
            res[kind] = r
        out[name] = res
    return out


def r5(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    sets = R14.common_rows(db)
    pat = re.compile(r"(?:encounter where|date was) (.+?) (?:was )?first documented")
    out = {}
    for name, kind in (("R13", "cc-dx"), ("SH10", "date")):
        rows = [r for r in sets[name] if r["item"]["kind"] == kind]
        status = {}
        for r in rows:
            it = r["item"]
            dx = pat.search(it["question"]).group(1).lower()
            encs = list(con.execute("select encounter_order, encounter_date, note_text from longitudinal_encounters "
                                    "where patient_id=? order by encounter_order", (it["patient_id"],)))
            gold = next(i for i, (_, _, n) in enumerate(encs) if n == it["evidence"][0])
            first = next((i for i, (_, _, n) in enumerate(encs) if dx in n.lower()), None)
            status[it["id"]] = "absent" if first is None else "earlier" if first < gold else "later" if first > gold else "agrees"
        pol = {"local": lambda r: r["L"], "cloud whole": lambda r: r["W"],
               "cascade": lambda r: r["L"] if r["conf"] >= R14.TAU or r["L"] == r["Gred"] else r["Wred"]}
        # verbatim names rarely appear in the first note (paraphrased there, named in later problem lists), so "clean"
        # drops only the labels the text contradicts: the name already appears in an earlier encounter
        clean = [r for r in rows if status[r["item"]["id"]] != "earlier"]
        diff = lambda S: DR.mean_ci([{"patient_id": r["pid"], "loss": float(pol["cascade"](r) == r["gold"]) - float(pol["local"](r) == r["gold"])} for r in S])
        out[f"{name} {kind}"] = {
            "n": len(rows), "label_vs_text": {s: sum(v == s for v in status.values()) for s in ("agrees", "earlier", "later", "absent")},
            "accuracy_all": {k: sum(f(r) == r["gold"] for r in rows) / len(rows) for k, f in pol.items()},
            "accuracy_clean": {k: sum(f(r) == r["gold"] for r in clean) / max(1, len(clean)) for k, f in pol.items()},
            "cascade_minus_local_all": diff(rows), "cascade_minus_local_clean": diff(clean) if clean else None}
    return out


def r1w(db):
    """R1 in the teammate's measure (session-abstention Part A): share of the patient's clinical words
    (deleg_common.content_words) covered by the union of what was sent; same policies and orders as R1."""
    sets = R14.common_rows(db)
    tau = R14.TAU
    out = {}
    for name, rows in (("LongHealth order 0", sets["LH0"]), ("Synthetic Hospital round-10 set", sets["SH10"]),
                       ("Round 13", sets["R13"])):
        for r in rows:
            S = sentence_sets(r)
            r["S"] = {"all": DC.content_words(r["item"]["documents"]), "gate": DC.content_words(" ".join(S["gate"])),
                      "d50": DC.content_words(" ".join(S["d50"]))}
        pol = {"repaired (de-identified whole fallback)": lambda r: (set(), False) if r["conf"] >= tau else
                   ((r["S"]["gate"], False) if r["L"] == r["Gred"] else (r["S"]["all"], True)),
               "50% fallback (round 14)": lambda r: (set(), False) if r["conf"] >= tau else
                   ((r["S"]["gate"], False) if r["L"] == r["Gred"] else (r["S"]["gate"] | r["S"]["d50"], False))}
        out[name] = accounting(rows, pol)
    return out


def r3k(db):
    """Effective anonymity set of the string attacker (registry entries scoring at least as high as the patient)."""
    reg = LK.registry(db)
    vocab = set().union(*(dx for *_, dx in reg.values()))
    c15 = CC.rd(R / "round15/cloud.jsonl")
    prof = R15.profiles(db); mask = R15.masker(prof)
    out = {}
    for name, rows in ((k, v) for k, v in R14.common_rows(db).items() if k != "LH0"):
        ma = {r["item"]["id"]: (L.choice(c15[f"{r['item']['id']}|C-gate-mask"]["text"]), None) for r in rows if r["conf"] < R14.TAU}
        pids = sorted({r["pid"] for r in rows})
        res = {}
        for kind, texts in zip(("plain", "masked", "question+options"), R15.payloads(rows, mask, ma)):
            ks = []
            for p in pids:
                t = texts.get(p, "")
                hi, ti = LK.ranks(t, p, reg, vocab) if t.strip() else (0, len(reg))
                ks.append(len(reg) if ti is None else hi + ti)
            res[kind] = {"patients": len(ks), "median_k": st.median(ks), "share_k1": sum(k == 1 for k in ks) / len(ks),
                         "share_k_le_10": sum(k <= 10 for k in ks) / len(ks), "share_k_le_100": sum(k <= 100 for k in ks) / len(ks)}
        out[name] = res
    return out


if __name__ == "__main__":
    db = sys.argv[1]
    dst = Path(os.environ.get("REVIEW2_OUT", R / "review2-cpu.json"))
    out = json.loads(dst.read_text()) if dst.exists() else {}
    for name, f in (("R5", r5), ("R1", r1), ("R3", r3), ("R1w", r1w), ("R3k", r3k)):
        if name in sys.argv[2:] or (len(sys.argv) == 2 and name not in out):
            out[name] = f(db)
        print(f"## {name}\n" + json.dumps(out.get(name), indent=1), flush=True)
        dst.write_text(json.dumps(out, indent=1))
