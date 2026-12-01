"""Presidio vs the round-12 known-identifier redactor, on whole records (CPU, local only).

LongHealth (20 patients): leftover patient first name / surname / birth date, leftover provider surnames
("Dr. First Last" in the original), share of words removed. Synthetic Hospital (the 400 round-13 patients): leftover
provider surnames, and over-redaction: share of the patient's registry diagnosis names and home medication names that
Presidio destroys. Presidio: default analyzer (spaCy en_core_web_lg), every detected entity replaced by <TYPE>.

  STAGE=presidio in experiment.env (scripts/orx_run.sh runs it with ~/envs/presidio: Python 3.12, numpy,
  presidio-analyzer, presidio-anonymizer, en_core_web_lg 3.8.0); or: python scripts/presidio_check.py <synthetic hospital db>
"""
import json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import draft_retrieval as DR  # noqa: E402
import lh_common as L  # noqa: E402
import review_analyses as RA  # noqa: E402
import round12 as R12  # noqa: E402
import round15 as R15  # noqa: E402
import sh_items  # noqa: E402
from presidio_analyzer import AnalyzerEngine  # noqa: E402
from presidio_anonymizer import AnonymizerEngine  # noqa: E402

DOCTOR = re.compile(r"\bDr\.? ([A-Z][a-z]+)(?: ([A-Z][a-z]+))?")


def presidio():
    an, anon = AnalyzerEngine(), AnonymizerEngine()
    types = Counter()

    def red(text):
        out = []
        for chunk in re.split(r"(?<=\n\n)", text):  # spaCy has a 1M-character limit; paragraphs keep entities intact
            res = an.analyze(text=chunk, language="en")
            types.update(r.entity_type for r in res)
            out.append(anon.anonymize(text=chunk, analyzer_results=res).text)
        return "".join(out)
    return red, types


def has(word, text):
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


if __name__ == "__main__":
    db = sys.argv[1]
    pres, types = presidio()
    out = {}
    # LongHealth
    bench = L.load_benchmark(DR.DATA)
    items = {it["patient_id"]: it for it in L.build_items(bench, ("T1",))}
    rows = []
    for pid, it in sorted(items.items()):
        p, doc = bench[pid], it["documents"]
        first, last = p["name"].split()[0], p["name"].split()[-1]
        docs = {m.group(2) or m.group(1) for m in DOCTOR.finditer(doc)}
        ours, theirs = R12.redactor(it, p)(doc), pres(doc)
        for who, t in (("ours", ours), ("presidio", theirs)):
            rows.append({"who": who, "first": has(first, t), "surname": has(last, t),
                         "dob": any(f in t for f in RA.birthday_forms(p["birthday"])),
                         "providers_left": sum(has(d, t) for d in docs) / max(1, len(docs)),
                         "words_removed": 1 - len(t.split()) / len(doc.split())})
        print(pid, "done", flush=True)
    for who in ("ours", "presidio"):
        rs = [r for r in rows if r["who"] == who]
        out[f"LongHealth, {who}"] = {k: sum(r[k] for r in rs) / len(rs) for k in ("first", "surname", "dob", "providers_left", "words_removed")}
    # Synthetic Hospital, round-13 patients
    prof = R15.profiles(db)
    rs = {"ours": [], "presidio": []}
    for it in sh_items.complaints(db):
        doc, p = it["documents"], prof[it["patient_id"]]
        docs = {m.group(2) or m.group(1) for m in DOCTOR.finditer(doc)}
        dx = [d for d in p["dx"] if d.lower() in doc.lower()]
        meds = [m for m in p["meds"] if m.lower() in doc.lower()]
        for who, t in (("ours", R12.redactor(it, None)(doc)), ("presidio", pres(doc))):
            rs[who].append({"providers_left": sum(has(d, t) for d in docs) / max(1, len(docs)),
                            "dx_destroyed": sum(d.lower() not in t.lower() for d in dx) / max(1, len(dx)),
                            "meds_destroyed": sum(m.lower() not in t.lower() for m in meds) / max(1, len(meds)),
                            "words_removed": 1 - len(t.split()) / len(doc.split())})
    for who, r in rs.items():
        out[f"Synthetic Hospital, {who}"] = {k: sum(x[k] for x in r) / len(r) for k in r[0]}
    out["presidio entity counts"] = dict(types.most_common())
    for k, v in out.items():
        print(k, json.dumps({a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()}))
    dst = Path(DR.os.environ.get("LH_OUT", ROOT / "out")) / DR.os.environ.get("ORX_COMMIT", "local")[:12]
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "presidio-check.json").write_text(json.dumps(out, indent=1))
