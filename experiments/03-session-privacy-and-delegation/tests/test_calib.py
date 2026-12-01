"""Tests for Direction 3 (calibrated minimization). CPU only; no model weights.

  python -m pytest -q tests/test_calib.py
"""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import calib_common as K  # noqa: E402
import selqa_common as C  # noqa: E402

np = pytest.importorskip("numpy")


# ------------------------------------------------------------------ p-values

def test_hb_pvalue_matches_closed_form():
    # All-zero losses: Hoeffding gives (1 - alpha)^n, below the Bentkus term e * (1 - alpha)^n.
    assert K.hb_pvalue([0.0] * 100, 0.1) == pytest.approx(0.9 ** 100, rel=1e-9)
    assert K.hb_pvalue([0.2] * 50, 0.1) == 1.0


def test_wsr_pvalue_basic_behaviour():
    assert K.wsr_pvalue([0.0] * 100, 0.1) < 1e-3
    assert K.wsr_pvalue([0.3] * 100, 0.1) == 1.0
    low_variance = [0.49, 0.51] * 150  # mean 0.50 against a 0.51 target: only a variance-aware test sees it
    assert K.wsr_pvalue(low_variance, 0.51) < 0.05
    assert K.hb_pvalue(low_variance, 0.51) > 0.5


def test_binomial_cdf_against_direct_sum():
    n, p, k = 30, 0.2, 7
    direct = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    assert math.exp(K._log_binom_cdf(k, n, p)) == pytest.approx(direct, rel=1e-9)


@pytest.mark.parametrize("method", ["hb", "wsr"])
def test_learn_then_test_keeps_family_wise_error_under_delta(method):
    rng = np.random.default_rng(1)
    true = np.linspace(0.02, 0.30, 10)
    alpha, delta, n, trials = 0.1, 0.1, 150, 300
    bad = 0
    for _ in range(trials):
        u = rng.random(n)
        losses = (u[:, None] < true[None, :]).astype(float) if method == "hb" else np.clip(2 * u[:, None] * true[None, :], 0, 1)
        p = [K.pvalue(method, losses[:, j], alpha, delta) for j in range(10)]
        bad += any(true[j] > alpha for j in K.fixed_sequence(p, range(10), delta))
    assert bad / trials <= delta + 3 * math.sqrt(delta * (1 - delta) / trials)


def test_fixed_sequence_stops_at_first_failure_and_bonferroni_does_not():
    p = [0.001, 0.01, 0.2, 0.001]
    assert K.fixed_sequence(p, range(4), 0.05) == [0, 1]
    assert K.bonferroni(p, 0.05) == [0, 1, 3]


def test_learn_then_test_certifies_a_safe_grid():
    n, m = 400, len(K.GRID)
    unit = {"degradation_rate": [[0.0] * m for _ in range(n)],
            "quality_mean": [[0.5] * m for _ in range(n)]}  # zero drop everywhere
    res = K.learn_then_test(unit, ["quality_mean", "degradation_rate"])
    assert res["certified"] == list(range(m))


# ------------------------------------------------------------------ losses, contexts, safety

def test_unit_losses_and_targets():
    assert K.unit_loss("quality_mean", 0.8, 0.8, 0, 0) == 0.5
    assert K.to_original("quality_mean", K.unit_loss("quality_mean", 0.8, 0.5, 0, 0)) == pytest.approx(0.3)
    assert K.unit_target("quality_mean") == pytest.approx((K.RISKS["quality_mean"]["target"] + 1) / 2)
    assert K.unit_loss("degradation_rate", 0.8, 0.5, 0, 0) == 1.0
    assert K.unit_loss("degradation_rate", 0.8, 0.6, 0, 0) == 0.0
    assert K.unit_loss("safety_omission", 0, 0, 4, 1) == 0.75
    assert K.unit_loss("safety_omission", 0, 0, 0, 0) == 0.0


NOTE = "Patient admitted with pneumonia.\nAllergic to penicillin since childhood.\nStarted on ceftriaxone today.\nDischarged home in stable condition."
SPANS = [list(s[:2]) for s in C.split_sentences(NOTE)]


def test_context_at_threshold():
    scores = [0.9, 0.2, 0.6, 0.1]
    assert K.context_at(NOTE, SPANS, scores, 0.5)[1] == [0, 2]
    assert K.context_at(NOTE, SPANS, scores, 0.0)[1] == [0, 1, 2, 3]
    text, kept = K.context_at(NOTE, SPANS, scores, 0.95)
    assert kept == [0] and text == "Patient admitted with pneumonia."


def test_safety_proxy():
    assert K.safety_sentences(NOTE, SPANS) == [1]
    assert K.SAFETY_PATTERN.search("On warfarin; INR 2.4") and K.SAFETY_PATTERN.search("eGFR 28")
    assert not K.SAFETY_PATTERN.search("Discharged home in stable condition.")


# ------------------------------------------------------------------ calibration set builder

TASKS = ["Question Answering", "Relation Extraction", "Temporal Information Extraction"]


def make_rows(start, count, aligned=True, note_len_words=40):
    rows = []
    for i in range(count):
        sentence = f"The patient number {start + i} received treatment alpha bravo charlie today."
        filler = " ".join(f"word{j}" for j in range(note_len_words))
        note = f"{filler}. {sentence} More text follows here for context."
        answer = sentence if aligned else "zulu yankee xray whiskey victor unrelated answer"
        rows.append({"patient_id": str(start + i), "task": TASKS[i % 3], "question": f"q{i}", "answer": answer, "note": note})
    return rows


def test_build_applies_original_filters_id_range_and_joint_splits():
    import calib_build_set as B

    test = make_rows(0, 30)
    pool = (make_rows(0, 30) + make_rows(30000, 300) + make_rows(40000, 90, aligned=False)
            + make_rows(5000, 60) + make_rows(50000, 30, note_len_words=2000))
    sets, report = B.build(pool, test, used={"30000", "30001"}, splits={"calibration": 60, "test": 30}, seed=1,
                           filters="original", min_patient_id=C.TRAINING_ID_MAX + 1)
    cal, tst = sets["calibration"], sets["test"]
    ids = [r["patient_id"] for r in cal + tst]
    assert len(cal) == 60 and len(tst) == 30 and len(set(ids)) == 90
    assert all(30002 <= int(i) < 30300 for i in ids)  # used, test, low-ID, unaligned and over-long notes all dropped
    assert report["dropped"]["alignment"] == 90 and report["dropped"]["id_range"] == 60 and report["dropped"]["length"] == 30
    assert {r["task"] for r in cal} == set(TASKS) and all("gold_spans" in r and r["evidence_recall"] >= 0.8 for r in cal + tst)
    assert report["splits"]["calibration"]["tasks"] == {t: 20 for t in TASKS}
    assert report["splits"]["test"]["tasks"] == {t: 10 for t in TASKS}


def test_build_refuses_a_prepare_script_with_other_filters(tmp_path, monkeypatch):
    import calib_build_set as B

    fake = tmp_path / "prepare_selector_dataset.py"
    fake.write_text("ELIGIBLE_TASKS = set()\ndef extract_gold_spans(*a, **k):\n    return None\n")
    monkeypatch.setattr(B, "PREPARE_SCRIPT", fake)
    with pytest.raises(SystemExit, match="no longer contains"):
        B.load_original_pipeline()


def write_lock_fixture(tmp_path, monkeypatch, cal_rows, test_rows):
    import calib_build_set as B

    src, used, orig = tmp_path / "pool.jsonl", tmp_path / "used.txt", tmp_path / "orig.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in cal_rows + test_rows))
    orig.write_text("".join(json.dumps(r) + "\n" for r in make_rows(0, 30)))
    used.write_text("")
    lock = tmp_path / "fresh_sets.lock.json"
    argv = ["file", "--input", str(src), "--test", str(orig), "--used-ids", str(used), "--outside-training-range",
            "--splits", "calibration=60,test=30", "--prefix", str(tmp_path / "fresh_"), "--lock", "--lock-path", str(lock)]
    assert B.main(argv) == 0
    monkeypatch.setattr(C, "FRESH_LOCK", lock)
    return argv, lock


def test_build_cli_writes_lock_and_never_overwrites(tmp_path, monkeypatch):
    import calib_build_set as B

    argv, lock = write_lock_fixture(tmp_path, monkeypatch, make_rows(30000, 120), [])
    pinned = C.pinned_test_set("fresh")
    assert pinned["patients"] == 30 and C.sha256_file(Path(pinned["path"])) == pinned["sha256"]
    assert C.fresh_calibration()["patients"] == 60
    assert json.loads(lock.read_text())["sets"]["test"]["sha256"] == pinned["sha256"]
    with pytest.raises(SystemExit, match="never overwritten"):
        B.main(argv)


# ------------------------------------------------------------------ end to end with stub models

def synthetic_records(start, count):
    rows = []
    for i in range(count):
        sentences = [f"Finding number {j} for case {start + i} was recorded on the ward today." for j in range(6)]
        if i % 3 == 0:
            sentences.insert(2, "Patient is allergic to penicillin and sulfa drugs.")
        rows.append({"patient_id": str(start + i), "task": TASKS[i % 3],
                     "question": f"What was finding number {i % 6} for case {start + i}?",
                     "answer": sentences[i % 6], "note": "\n".join(sentences)})
    return rows


def test_dry_run_score_sharded_sweep_certify(tmp_path):
    import calib_run as R

    cal, test = tmp_path / "cal.jsonl", tmp_path / "test.jsonl"
    cal.write_text("".join(json.dumps(r) + "\n" for r in synthetic_records(0, 60)))
    test.write_text("".join(json.dumps(r) + "\n" for r in synthetic_records(1000, 30)))
    out_root = tmp_path / "out"
    assert R.main(["score", "--dry-run", "--calibration", str(cal), "--test", str(test), "--out-root", str(out_root)]) == 0
    (run_dir,) = out_root.iterdir()
    jobs = C.read_jsonl(run_dir / "jobs.jsonl")
    plan = C.read_jsonl(run_dir / "plan.jsonl")
    assert len(plan) == 90 * (len(K.GRID) + 1) and len(jobs) < len(plan)  # identical contexts answered once

    with pytest.raises(SystemExit):  # certify refuses before every shard has finished
        R.main(["certify", "--run-dir", str(run_dir)])
    for shard in ("0/2", "1/2"):
        assert R.main(["sweep", "--run-dir", str(run_dir), "--shard", shard]) == 0
    answered = sum(len(C.read_jsonl(p)) for p in run_dir.glob("answers.shard*.jsonl"))
    assert answered == len(jobs)
    assert R.main(["sweep", "--run-dir", str(run_dir), "--shard", "0/2"]) == 0  # resume adds nothing
    assert sum(len(C.read_jsonl(p)) for p in run_dir.glob("answers.shard*.jsonl")) == len(jobs)

    assert R.main(["certify", "--run-dir", str(run_dir)]) == 0
    text = (run_dir / "certificate.md").read_text()
    assert "NOT VALID" in text and "dry run" in text and "Primary certificate" in text
    result = json.loads((run_dir / "certificate.json").read_text())
    for cert in result["certificates"]:
        cert_taus = [K.GRID[j] for j in cert["ltt"]["certified"]]
        assert cert_taus == sorted(cert_taus) and (not cert_taus or cert_taus[0] == 0.0)  # fixed-sequence prefix
    assert R.main(["certify", "--run-dir", str(run_dir)]) == 0
    assert len(list(run_dir.glob("certificate*.md"))) == 2  # never overwritten


def test_score_refuses_overlapping_sets(tmp_path):
    import calib_run as R

    rows = synthetic_records(0, 10)
    cal, test = tmp_path / "cal.jsonl", tmp_path / "test.jsonl"
    for path in (cal, test):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="also test patients"):
        R.main(["score", "--dry-run", "--calibration", str(cal), "--test", str(test), "--out-root", str(tmp_path / "o")])


def test_certificate_reports_when_calibration_and_test_patients_differ(tmp_path):
    import calib_run as R

    cal, test = tmp_path / "cal.jsonl", tmp_path / "test.jsonl"
    cal.write_text("".join(json.dumps(r) + "\n" for r in synthetic_records(100000, 60)))
    test.write_text("".join(json.dumps(r) + "\n" for r in synthetic_records(1000, 30)))
    assert R.main(["all", "--dry-run", "--calibration", str(cal), "--test", str(test), "--out-root", str(tmp_path / "o")]) == 0
    (run_dir,) = (tmp_path / "o").iterdir()
    text = (run_dir / "certificate.md").read_text()
    assert "Are calibration and test patients drawn alike?" in text
    assert "different parts of the dataset" in text and "by patient-ID band" in text and "Differences found" in text
    result = json.loads((run_dir / "certificate.json").read_text())
    assert any("different parts of the dataset" in w for w in result["exchangeability"]["warnings"])


def test_fresh_sets_flow_through_both_runners(tmp_path, monkeypatch):
    import calib_run as R
    import selqa_run

    write_lock_fixture(tmp_path, monkeypatch, make_rows(30000, 150), [])
    # 300-patient runner on the fresh test set: Laya is left out, the ID-band table appears, no reproduction check.
    assert selqa_run.main(["--dry-run", "--test-set", "fresh", "--out-root", str(tmp_path / "q")]) == 0
    (q_dir,) = (tmp_path / "q").iterdir()
    manifest = json.loads((q_dir / "manifest.json").read_text())["identity"]
    assert manifest["data"]["test_set"] == "fresh" and not set(C.LAYA_CONDITIONS) & set(manifest["conditions"])
    report = (q_dir / "report.md").read_text()
    assert "fresh test set" in report and "By patient-ID band" in report and "Reproduction check" not in report
    # Direction 3 on the fresh sets: calibration comes from the lock file.
    assert R.main(["all", "--dry-run", "--test-set", "fresh", "--out-root", str(tmp_path / "c")]) == 0
    (c_dir,) = (tmp_path / "c").iterdir()
    ident = json.loads((c_dir / "manifest.json").read_text())["identity"]
    assert ident["data"]["test"]["test_set"] == "fresh" and ident["data"]["calibration"]["patients"] == 60
    assert "Differences found" not in (c_dir / "certificate.md").read_text()  # drawn together, so alike
