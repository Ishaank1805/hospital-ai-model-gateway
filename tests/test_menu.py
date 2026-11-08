"""Tests for the disclosure-menu study (docs/prereg_menu.md). CPU only; no models.

  python -m pytest -q tests/test_menu.py
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import menu_common as M  # noqa: E402
import selqa_common as C  # noqa: E402

np = pytest.importorskip("numpy")


# ------------------------------------------------------------------ grounding and helpers

def test_grounding_score():
    note = "Blood pressure was 140/90. Started on metoprolol for atrial fibrillation."
    assert M.grounding("metoprolol for atrial fibrillation", note) == 1.0
    assert M.grounding("HR stands for heart rate", note) == pytest.approx(0.0)
    assert M.grounding("the and was", note) is None
    assert 0 < M.grounding("metoprolol and aspirin", note) < 1


def test_necessary_disclosure_picks_the_smallest_cut_within_target():
    per = [{"full": (0.0, 1.0), "0.5": (0.01, 0.3), "0.9": (0.10, 0.1)} for _ in range(10)]
    assert M.necessary_disclosure(per) == pytest.approx(0.3)
    per = [{"full": (0.0, 1.0), "0.5": (0.05, 0.3)} for _ in range(10)]
    assert M.necessary_disclosure(per) == 1.0


def test_unknown_reader_is_refused_and_the_reference_is_the_hosted_gpt_oss():
    with pytest.raises(SystemExit, match="unknown reader"):
        M.make_engine("gemini", "hf", True)
    assert "gemini" not in M.READERS
    assert M.DEFAULT_REFERENCE == "gpt-oss-120b" == max(M.READERS, key=lambda r: M.STRENGTH_RANK[r])
    assert M.READERS["gpt-oss-120b"]["hosted"] and M.FALLBACK_REFERENCES == ("qwen2.5-32b-awq", "qwen2.5-14b")


# ------------------------------------------------------------------ statistics

def test_certificate_power_needs_enough_patients():
    level = M.DELTA / 4
    assert M.pvalues([0.0] * 400, level)["p"] <= level   # a cut that loses nothing is certifiable with 400 patients
    assert M.pvalues([0.0] * 100, level)["p"] > level    # but not with 100
    assert M.pvalues([0.05] * 400, level)["p"] > level   # and a cut losing 5 points never is


def test_cluster_bootstrap_recovers_a_planted_interaction():
    rng = random.Random(0)
    rows = []
    for pid in range(300):
        g = rng.random()
        for c in (-1.5, -0.5, 0.5, 1.5):
            rows.append({"patient_id": str(pid), "c": c, "g": g, "loss": 0.01 + 0.02 * c * (g - 0.5) + rng.gauss(0, 0.03)})
    fit = M.cluster_bootstrap_ols(rows, lambda r: [1.0, r["c"], r["g"] - 0.5, r["c"] * (r["g"] - 0.5)], 3, resamples=300)
    assert fit["ci_low"] > 0 and fit["estimate"] == pytest.approx(0.02, abs=0.006)
    null = [{**r, "loss": 0.01 + rng.gauss(0, 0.03)} for r in rows]
    fit0 = M.cluster_bootstrap_ols(null, lambda r: [1.0, r["c"], r["g"] - 0.5, r["c"] * (r["g"] - 0.5)], 3, resamples=300)
    assert fit0["ci_low"] < 0 < fit0["ci_high"]


# ------------------------------------------------------------------ set builder

def pool_rows():
    rows = []
    tasks = list(M.QTYPES) + ["Summarization"]
    for pid in list(range(25000, 25400)) + list(range(130000, 130200)) + list(range(100, 150)):
        for t in tasks:
            note = f"Patient {pid} was admitted with chest pain. HR was 110 on arrival. Started on aspirin. " * 3
            answer = "HR stands for heart rate" if t == "Abbreviation Expansion" else "Started on aspirin"
            rows.append({"patient_id": pid, "task": t, "question": f"q {t}", "answer": answer, "note": note})
    return rows


def test_builder_draws_four_types_in_bands_and_excludes_used_patients(tmp_path):
    import menu_build_sets as MB

    sets, report = MB.build(pool_rows(), excluded={"25000", "25001"}, sizes={"calibration": 40, "test": 20, "shift": 10}, seed=1)
    for name, per in (("calibration", 40), ("test", 20), ("shift", 10)):
        recs = sets[name]
        assert len(recs) == 4 * per and {r["qtype"] for r in recs} == set(M.QTYPE_ORDER)
        assert len({r["patient_id"] for r in recs}) == len(recs)  # one question per patient
    main_ids = {int(r["patient_id"]) for r in sets["calibration"] + sets["test"]}
    assert all(M.BAND_MAIN[0] <= i <= M.BAND_MAIN[1] for i in main_ids) and not main_ids & {25000, 25001}
    assert all(int(r["patient_id"]) >= M.BAND_SHIFT[0] for r in sets["shift"])
    assert not {r["patient_id"] for r in sets["calibration"]} & {r["patient_id"] for r in sets["test"]}
    g = report["splits"]["calibration"]["grounding_by_qtype"]
    assert g["terminology"] < g["patient_fact"]
    assert report["dropped"]["task"] > 0 and report["dropped"]["id_range"] > 0


def test_builder_cli_writes_a_lock_and_never_overwrites(tmp_path):
    import menu_build_sets as MB

    src = tmp_path / "pool.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in pool_rows()))
    argv = ["file", "--input", str(src), "--calibration", "20", "--test", "10", "--shift", "5",
            "--prefix", str(tmp_path / "menu_"), "--lock", "--lock-path", str(tmp_path / "lock.json")]
    assert MB.main(argv) == 0
    lock = json.loads((tmp_path / "lock.json").read_text())
    assert set(lock["sets"]) == {"calibration", "test", "shift"} and lock["sets"]["calibration"]["patients"] == 80
    with pytest.raises(SystemExit, match="never overwritten"):
        MB.main(argv)


# ------------------------------------------------------------------ the menu's choice

def fake_run(tmp_path, n_cal, local_good=True, reference_cut_good=True, reference="qwen2.5-14b", reference_scope_only=False):
    """A run directory with two readers on one question type, built directly so the outcome is known."""
    run_dir = tmp_path / "run"
    (run_dir / "answers").mkdir(parents=True)
    C.write_json_new(run_dir / "manifest.json", {"identity": {"dry_run": True, "limit": None, "git_commit": None,
                                                              "selector": {"stub": True}}})
    patients, plan, jobs, answers = [], [], [], {reference: [], "qwen2.5-7b": []}
    for role, count, base in (("calibration", n_cal, 30000), ("test", 60, 60000), ("shift", 30, 120000)):
        for i in range(count):
            pid, gold = str(base + i), f"aspirin {i} daily"
            patients.append({"role": role, "index": i, "patient_id": pid, "qtype": "patient_fact", "task": "Question Answering",
                             "gold": gold, "grounding": 0.9, "passes_original_filter": True, "spans": [], "scores": [],
                             "safety": [], "note_tokens": 100, "note_chars": 500})
            for tau in M.GRID:
                lab = M.tau_label(tau)
                key = f"{role}-{i}-{lab}"
                jobs.append({"key": key, "question": "q", "context": "c"})
                plan.append({"role": role, "patient_id": pid, "cut": lab, "key": key, "tokens": 100 if tau is None else 30,
                             "share": 1.0 if tau is None else 0.3, "safety_total": 0, "safety_kept": 0})
                if not reference_scope_only or (role, lab) in M.REFERENCE_SCOPE:
                    answers[reference].append({"key": key, "answer": gold if (tau is None or reference_cut_good) else "unknown"})
                answers["qwen2.5-7b"].append({"key": key, "answer": gold if local_good else "unknown"})
    for name, rows in (("patients", patients), ("plan", plan), ("jobs", jobs), ("loo", []), ("loo_jobs", [])):
        (run_dir / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run_dir / "sessions.jsonl").write_text("")
    for reader, rows in answers.items():
        (run_dir / "answers" / reader).mkdir()
        (run_dir / "answers" / reader / "shard-0-of-1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run_dir


def run_menu(run_dir, reference="qwen2.5-14b"):
    import menu_run as R

    R.cmd_menu(argparse.Namespace(run_dir=run_dir, reference=reference, local="qwen2.5-7b", price_per_mtok=None))
    return json.loads(next(run_dir.glob("menu_report*.json")).read_text())


def test_menu_picks_a_local_model_that_matches_the_reference(tmp_path):
    res = run_menu(fake_run(tmp_path, n_cal=600))
    entry = res["menu"]["patient_fact"]
    assert entry["reader"] == "qwen2.5-7b" and entry["local"] and entry["share_sent"] == 0.0 and not entry["is_fallback"]
    assert res["verdicts"]["quality_non_inferior_to_reference"] and res["verdicts"]["sends_less_than_reference_whole_note"]
    assert res["verdicts"]["record_types_with_a_smaller_or_local_model"] == ["patient_fact"]
    frozen = json.loads((tmp_path / "run" / "menu.json").read_text())
    assert frozen["entries"]["patient_fact"]["reader"] == "qwen2.5-7b"


def test_menu_cuts_the_reference_when_the_local_model_is_poor(tmp_path):
    res = run_menu(fake_run(tmp_path, n_cal=600, local_good=False))
    entry = res["menu"]["patient_fact"]
    assert entry["reader"] == "qwen2.5-14b" and entry["cut"] != "full" and entry["share_sent"] == pytest.approx(0.3)


def test_menu_falls_back_when_too_few_patients_to_certify(tmp_path):
    res = run_menu(fake_run(tmp_path, n_cal=90))
    entry = res["menu"]["patient_fact"]
    assert entry["is_fallback"] and entry["reader"] == "qwen2.5-14b" and entry["cut"] == "full"


def test_validate_flags_the_shift_and_reads_the_frozen_menu(tmp_path):
    import menu_run as R

    run_dir = fake_run(tmp_path, n_cal=600)
    run_menu(run_dir)
    R.cmd_validate(argparse.Namespace(run_dir=run_dir, menu=None))
    res = json.loads((run_dir / "validation.json").read_text())
    assert any("another part of the dataset" in w for w in res["shift_flags"])
    assert res["within_target_by_qtype"]["patient_fact"] is True


# ------------------------------------------------------------------ the demo, end to end, with sharding

def test_demo_pipeline_and_sharded_answers(tmp_path):
    import menu_run as R

    md = R.cmd_demo(argparse.Namespace(out_root=str(tmp_path)))
    run_dir = md.parent
    for name in ("analysis.md", "menu_report.md", "validation.md", "menu.json"):
        assert (run_dir / name).exists()
    assert "NOT VALID" in (run_dir / "analysis.md").read_text()
    # A second reader answered in two shards covers every context exactly once.
    for shard in ("0/2", "1/2"):
        R.cmd_answer(argparse.Namespace(run_dir=run_dir, reader="llama3.2-3b", shard=shard, loo=None, model_path=None,
                                        batch_size=8, tensor_parallel=1))
    keys = [json.loads(l)["key"] for p in (run_dir / "answers" / "llama3.2-3b").glob("*.jsonl") for l in p.read_text().splitlines()]
    assert sorted(keys) == sorted(json.loads(l)["key"] for l in (run_dir / "jobs.jsonl").read_text().splitlines())
    R.cmd_answer(argparse.Namespace(run_dir=run_dir, reader="llama3.2-3b", shard="0/2", loo=None, model_path=None,
                                    batch_size=8, tensor_parallel=1))
    assert len([1 for p in (run_dir / "answers" / "llama3.2-3b").glob("*.jsonl") for _ in p.read_text().splitlines()]) == len(keys)


# ------------------------------------------------------------------ the hosted Step 3 reference

class _Resp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_groq_engine_needs_a_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        M.make_engine("gpt-oss-120b", "hf", False)


def test_groq_engine_sends_low_hidden_reasoning_and_caps_the_answer(monkeypatch):
    import urllib.request

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    sent = {}

    def fake_urlopen(req, timeout):
        sent["body"] = json.loads(req.data)
        sent["auth"] = req.headers.get("Authorization")
        sent["agent"] = req.get_header("User-agent")
        return _Resp(json.dumps({"model": "openai/gpt-oss-120b", "choices": [{"message": {"content": "  word " * 300},
                                 "finish_reason": "stop"}], "usage": {"total_tokens": 900, "completion_tokens": 320}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    engine = M.GroqEngine("gpt-oss-120b", lambda t: " ".join(t.split()[:100]), "first 100 words (test)")
    (out,) = engine.answer_batch([("What was given?", "Aspirin was given.")])
    body = sent["body"]
    assert body["model"] == "openai/gpt-oss-120b" and body["reasoning_effort"] == "low"
    assert body["include_reasoning"] is False and body["temperature"] == 0.0 and body["max_completion_tokens"] == 1024
    assert body["messages"][0]["content"] == C.SYSTEM_PROMPT and "Aspirin was given." in body["messages"][1]["content"]
    assert sent["auth"] == "Bearer test-key"
    assert sent["agent"] == M.USER_AGENT and not sent["agent"].lower().startswith("python")  # Cloudflare 1010
    assert len(out["answer"].split()) == 100 and out["finish_reason"] == "stop"
    assert engine.identity["served_model"] == "openai/gpt-oss-120b"


def test_groq_engine_stops_cleanly_at_the_daily_cap(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"retry-after": "3600"}, io.BytesIO(b"{}"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    engine = M.GroqEngine("gpt-oss-120b", lambda t: t, "test")
    with pytest.raises(SystemExit, match="daily cap"):
        engine.answer_batch([("q", "c")])


def test_menu_against_a_hosted_reference_that_answered_only_its_scope(tmp_path):
    run_dir = fake_run(tmp_path, n_cal=600, reference="gpt-oss-120b", reference_scope_only=True)
    res = run_menu(run_dir, reference=None)
    assert res["reference"] == "gpt-oss-120b" and res["reference_hosted"] and res["reference_empty_answers"] == 0
    entry = res["menu"]["patient_fact"]
    assert entry["reader"] == "qwen2.5-7b" and entry["local"]
    assert "reference, fixed cut 0.5" in res["test"]["overall"] and res["test"]["overall"]["reference, fixed cut 0.5"]["share"] == pytest.approx(0.3)


def test_reference_never_falls_back_on_its_own(tmp_path):
    run_dir = fake_run(tmp_path, n_cal=600)  # no gpt-oss-120b answers
    with pytest.raises(SystemExit, match="Record the switch"):
        run_menu(run_dir, reference=None)
    res = run_menu(run_dir, reference="qwen2.5-14b")
    assert res["reference"] == "qwen2.5-14b"
    frozen = json.loads((run_dir / res["frozen_menu"]).read_text())
    assert frozen["reference_named_explicitly"] is True


def test_each_menu_run_freezes_its_own_file_and_validate_needs_to_be_told_which(tmp_path):
    import menu_run as R

    run_dir = fake_run(tmp_path, n_cal=600)
    R.cmd_menu(argparse.Namespace(run_dir=run_dir, reference="qwen2.5-14b", local="qwen2.5-7b", price_per_mtok=None))
    R.cmd_menu(argparse.Namespace(run_dir=run_dir, reference="qwen2.5-14b", local=None, price_per_mtok=None))
    menus = sorted(p.name for p in run_dir.glob("menu*.json") if not p.name.startswith("menu_report"))
    assert len(menus) == 2 and "menu.json" in menus
    with pytest.raises(SystemExit, match="name the one to validate"):
        R.cmd_validate(argparse.Namespace(run_dir=run_dir, menu=None))
    second = run_dir / [m for m in menus if m != "menu.json"][0]
    R.cmd_validate(argparse.Namespace(run_dir=run_dir, menu=second))
    assert second.name in (run_dir / "validation.md").read_text()


def test_awq_loader_must_be_named():
    with pytest.raises(SystemExit, match="unknown AWQ loader"):
        M.make_engine("qwen2.5-32b-awq", "hf", True, awq_loader="guess")


def test_recheck_accepts_reproducible_answers_and_flags_altered_ones(tmp_path):
    import menu_run as R

    run_dir = R.cmd_demo(argparse.Namespace(out_root=str(tmp_path))).parent
    for reader in ("qwen2.5-0.5b", "qwen2.5-14b"):  # the demo answered both; 0.5B is the control
        R.cmd_recheck(argparse.Namespace(run_dir=run_dir, reader=reader, n=60, awq_loader="transformers",
                                         model_path=None, batch_size=16))
    summary_args = argparse.Namespace(run_dir=run_dir, control_host=None)
    first = json.loads(R.cmd_recheck_summary(summary_args).with_suffix(".json").read_text())
    host = first["control"]["host"]
    assert first["control"]["reader"] == "qwen2.5-0.5b" and first["control"]["exact"] == 1.0
    assert first["verdicts"][f"qwen2.5-14b|None|{host}"] == "ACCEPTED"
    with pytest.raises(SystemExit, match="on host elsewhere"):
        R.cmd_recheck_summary(argparse.Namespace(run_dir=run_dir, control_host="elsewhere"))
    # Tamper with 14B's stored answers: the recheck must notice.
    shard = run_dir / "answers" / "qwen2.5-14b" / "shard-0-of-1.jsonl"
    rows = [json.loads(l) for l in shard.read_text().splitlines()]
    shard.write_text("".join(json.dumps({**r, "answer": "altered " + r["answer"][::-1]}) + "\n" for r in rows))
    R.cmd_recheck(argparse.Namespace(run_dir=run_dir, reader="qwen2.5-14b", n=60, awq_loader="transformers",
                                     model_path=None, batch_size=16))
    second = json.loads(R.cmd_recheck_summary(summary_args).with_suffix(".json").read_text())
    latest_14b = [x for x in second["rechecks"] if x["reader"] == "qwen2.5-14b"][-1]
    assert latest_14b["exact"] == 0.0 and latest_14b["similarity"] < M.RECHECK_MIN_SIMILARITY
