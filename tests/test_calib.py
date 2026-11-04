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


def make_rows(start, count, note_len=200):
    return [{"patient_id": str(start + i), "task": TASKS[i % 3], "question": f"q{i}", "answer": "a",
             "note": "x" * note_len} for i in range(count)]


def test_build_set_excludes_used_and_matches_task_mix(tmp_path):
    import calib_build_set as B

    test = make_rows(0, 30)
    pool = make_rows(0, 30) + make_rows(1000, 300) + make_rows(5000, 50, note_len=10_000)
    chosen, report = B.build(pool, test, used={"1000", "1001"}, n=60, seed=1)
    ids = {r["patient_id"] for r in chosen}
    assert len(chosen) == 60 and not ids & ({str(i) for i in range(30)} | {"1000", "1001"})
    assert all(len(r["note"]) == 200 for r in chosen)  # long notes outside the test range are dropped
    assert report["task_counts"]["calibration"] == {t: 20 for t in TASKS}


def test_build_set_cli_refuses_to_overwrite(tmp_path):
    import calib_build_set as B

    test_file, used, src, out = tmp_path / "t.jsonl", tmp_path / "u.txt", tmp_path / "s.jsonl", tmp_path / "cal.jsonl"
    test_file.write_text("".join(json.dumps(r) + "\n" for r in make_rows(0, 30)))
    used.write_text("")
    src.write_text("".join(json.dumps(r) + "\n" for r in make_rows(1000, 120)))
    common = ["file", "--input", str(src), "--test", str(test_file), "--used-ids", str(used), "--n", "30", "--out", str(out)]
    assert B.main(common) == 0 and out.exists() and (tmp_path / "cal.jsonl.manifest.json").exists()
    with pytest.raises(SystemExit):
        B.main(common)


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
