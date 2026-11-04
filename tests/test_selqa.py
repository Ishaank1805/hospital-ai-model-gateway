"""Tests for the selqa300 experiment code. CPU only; no model weights needed.

  python -m pytest -q tests/test_selqa.py
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import selqa_common as C  # noqa: E402


def words(text):
    return len(text.split())


# ------------------------------------------------------------------ prompt and metrics

def test_system_prompt_is_the_original():
    assert C.SYSTEM_PROMPT == ("You are a precise clinical documentation assistant. Answer the question based strictly "
                               "on the provided documentation. Keep the answer concise and accurate.")


def test_prompt_layout_is_the_original():
    prompt = C.build_prompt("CTX", "Q?")
    assert prompt.startswith("You are a clinical documentation assistant. Answer the question based strictly on "
                             "the provided clinical notes.\nKeep the answer concise and clinically accurate.\n\n")
    assert prompt.endswith("Clinical Documentation:\nCTX\n\nQuestion: Q?\n\nAnswer:")


def test_legacy_metrics_keep_the_original_quirks():
    # Set overlap {the, patient} = 2, divided by token counts that include repeats (3 and 4).
    m = C.legacy_metrics("the the patient", "the patient was stable")
    p, r = 2 / 3, 2 / 4
    assert m["legacy_precision"] == round(p, 4)
    assert m["legacy_recall"] == round(r, 4)
    assert m["legacy_f1"] == round(2 * p * r / (p + r), 4)
    assert m["entity_recall"] == 0.5  # {the, patient} of {the, patient, was, stable}
    assert C.legacy_metrics("", "anything")["legacy_f1"] == 0.0
    assert C.legacy_metrics("x", "a b")["entity_recall"] == 1.0  # no gold terms of 3+ characters


def test_squad_f1():
    assert C.squad_f1("The cat sat.", "cat sat") == 1.0
    assert C.squad_f1("dog", "cat") == 0.0
    assert C.squad_f1("", "") == 1.0
    assert C.squad_f1("", "cat") == 0.0
    p, r = 2 / 3, 2 / 4  # Counter overlap counts "cat" once
    assert C.squad_f1("cat cat sat", "cat sat on mat") == pytest.approx(2 * p * r / (p + r))


def test_legacy_token_estimate_matches_the_original():
    assert C.legacy_token_estimate("") == 0
    assert C.legacy_token_estimate("one") == 1
    assert C.legacy_token_estimate("a b c d e f g h i j") == 13
    assert C.legacy_reduction_pct("a b c d e f g h i j", "a b c") == 76.92  # (13 - 3) / 13


# ------------------------------------------------------------------ sentences and matched baselines

def test_split_sentences_protects_titles_and_numbers():
    note = "Seen by Dr. Smith on admission. Dose given at 10. Then reassessed later.\nPlan: follow up in two weeks."
    assert [t for _, _, t in C.split_sentences(note)] == [
        "Seen by Dr. Smith on admission.",
        "Dose given at 10. Then reassessed later.",
        "Plan: follow up in two weeks.",
    ]


def test_split_sentences_drops_short_fragments_and_keeps_offsets():
    note = "  Short.\nThis sentence is long enough.  "
    sentences = C.split_sentences(note)
    assert [t for _, _, t in sentences] == ["This sentence is long enough."]
    s, e, t = sentences[0]
    assert note[s:e] == t


NOTE = "\n".join(f"Sentence number {i} about the patient today." for i in range(20))  # 7 words each


def sentence_numbers(context):
    return [int(line.split()[2]) for line in context.split("\n")]


def test_random_matched_is_reproducible_and_in_source_order():
    a = C.random_matched(NOTE, "p1", 30, words)
    assert a == C.random_matched(NOTE, "p1", 30, words)
    numbers = sentence_numbers(a["context"])
    assert numbers == sorted(numbers)
    assert C.random_matched(NOTE, "p2", 30, words)["context"] != a["context"]


def test_matching_rounds_to_the_nearest_length():
    # Sentences are 7 words: 4 give 28 and 5 give 35.
    for build in (lambda t: C.random_matched(NOTE, "p1", t, words), lambda t: C.lead_matched(NOTE, t, words)):
        under = build(30)  # 28 is 2 short, 35 would be 5 over: stay at 28
        assert (under["tokens"], under["n_sentences"], under["over_target"]) == (28, 4, False)
        over = build(32)  # 28 is 4 short, 35 is 3 over: go to 35
        assert (over["tokens"], over["n_sentences"], over["over_target"]) == (35, 5, True)


def test_random_matching_skips_a_long_sentence_instead_of_stopping():
    long_one = "This one sentence is far longer than all of the others put together, by a wide margin indeed."
    note = long_one + "\n" + "\n".join(f"Short sentence {i} here." for i in range(10))  # 4 words each
    for pid in ("a", "b", "c", "d", "e"):
        built = C.random_matched(note, pid, 16, words)
        assert built["tokens"] == 16 and long_one not in built["context"]


def test_lead_matched_is_a_prefix():
    assert sentence_numbers(C.lead_matched(NOTE, 30, words)["context"]) == [0, 1, 2, 3]


def test_matched_keeps_one_sentence_when_none_fits():
    for built in (C.random_matched(NOTE, "p1", 3, words), C.lead_matched(NOTE, 3, words)):
        assert built["n_sentences"] == 1 and built["over_target"] and not built["is_empty"]


def test_matched_is_empty_when_the_selector_is():
    for built in (C.random_matched(NOTE, "p1", 0, words), C.lead_matched(NOTE, 0, words)):
        assert built["context"] == C.EMPTY_PLACEHOLDER and built["is_empty"]


# ------------------------------------------------------------------ statistics and verdicts

def test_bootstrap_constant_difference():
    res = C.paired_bootstrap([0.1] * 50, ["a"] * 25 + ["b"] * 25, 2000, 1)
    assert res["mean_diff"] == pytest.approx(0.1)
    assert res["ci_low"] == pytest.approx(0.1) and res["ci_high"] == pytest.approx(0.1)


def test_bootstrap_interval_is_reasonable():
    import numpy as np
    diffs = np.random.default_rng(0).normal(0.05, 0.1, 300)
    res = C.paired_bootstrap(diffs, ["a", "b", "c"] * 100, 4000, 2)
    half_width = 1.96 * 0.1 / np.sqrt(300)
    assert res["ci_low"] < diffs.mean() < res["ci_high"]
    assert (res["ci_high"] - res["ci_low"]) / 2 == pytest.approx(half_width, rel=0.2)
    assert res == C.paired_bootstrap(diffs, ["a", "b", "c"] * 100, 4000, 2)


def test_verdicts():
    m = 0.02
    assert C.verdict_noninferiority(0.001, 0.03, m) == "BETTER"
    assert C.verdict_noninferiority(-0.019, 0.01, m) == "NON-INFERIOR"
    assert C.verdict_noninferiority(-0.05, -0.021, m) == "WORSE"
    assert C.verdict_noninferiority(-0.03, 0.01, m) == "INCONCLUSIVE"
    assert C.verdict_superiority(0.001, 0.02) == "BETTER"
    assert C.verdict_superiority(-0.02, -0.001) == "WORSE"
    assert C.verdict_superiority(-0.01, 0.01) == "NO DIFFERENCE SHOWN"


# ------------------------------------------------------------------ Laya inputs

def laya_report(path, records, sha, texts=None):
    rows = [{"patient_id": r["patient_id"], "method": "laya",
             "selection": {"text": (texts or {}).get(r["patient_id"], r["note"].split("\n")[0])}} for r in records]
    rows += [{"patient_id": r["patient_id"], "method": "lexical", "selection": {"text": "x"}} for r in records]
    path.write_text(json.dumps({"manifest": {"dataset_sha256": sha}, "rows": rows, "complete": True}))
    return path


RECORDS = [{"patient_id": str(i), "task": t, "question": "What happened to the patient today?",
            "answer": "Sentence number 1 about the patient today.", "note": NOTE, "index": i}
           for i, t in enumerate(["Question Answering", "Relation Extraction", "Temporal Information Extraction"] * 2)]


def test_laya_selections_load_when_the_hash_matches(tmp_path):
    texts, check = C.load_laya_selections(laya_report(tmp_path / "l.json", RECORDS, "abc"), RECORDS, "abc")
    assert set(texts) == {r["patient_id"] for r in RECORDS} and check["hash_matches"]


def test_laya_selections_need_matching_text_when_the_hash_differs(tmp_path):
    _, check = C.load_laya_selections(laya_report(tmp_path / "ok.json", RECORDS, "other"), RECORDS, "abc")
    assert check["content_check"].startswith("passed")
    bad = laya_report(tmp_path / "bad.json", RECORDS, "other",
                      {r["patient_id"]: "completely different words that are not anywhere in this note at all"
                       for r in RECORDS})
    with pytest.raises(SystemExit):
        C.load_laya_selections(bad, RECORDS, "abc")


def test_laya_selections_refuse_missing_patients(tmp_path):
    path = laya_report(tmp_path / "l.json", RECORDS[:3], "abc")
    with pytest.raises(SystemExit):
        C.load_laya_selections(path, RECORDS, "abc")


# ------------------------------------------------------------------ end to end with stub models

@pytest.mark.skipif(not (C.PORTED_ISHAAN / "section_extractor.py").exists(),
                    reason="run scripts/selqa_import.sh first")
def test_dry_run_end_to_end(tmp_path):
    import selqa_run

    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "index"}) + "\n" for r in RECORDS))
    tuned = laya_report(tmp_path / "tuned.json", RECORDS, None)
    base = laya_report(tmp_path / "base.json", RECORDS, None)
    common = ["--dry-run", "--data", str(data), "--laya-tuned", str(tuned), "--laya-base", str(base)]
    assert selqa_run.main(common + ["--out-root", str(tmp_path / "out")]) == 0

    (run_dir,) = (tmp_path / "out").iterdir()
    predictions = C.read_jsonl(run_dir / "predictions.jsonl")
    assert len(predictions) == len(RECORDS) * len(C.CONDITIONS)
    report = (run_dir / "report.md").read_text()
    assert "NO VERDICT" in report and "dry run" in report and "WITHHELD" in report
    sizes = {r["patient_id"]: r["context_tokens"] for r in predictions if r["condition"] == "pubmedbert_selector"}
    for r in predictions:
        if r["condition"] in C.MATCHED_CONDITIONS and not r["over_target"]:
            assert r["context_tokens"] <= sizes[r["patient_id"]]

    # Resuming a finished run adds no rows and writes a second report instead of overwriting the first.
    assert selqa_run.main(common + ["--resume", str(run_dir)]) == 0
    assert len(C.read_jsonl(run_dir / "predictions.jsonl")) == len(predictions)
    assert len(list(run_dir.glob("report*.md"))) == 2

    # A resume with different settings is refused.
    with pytest.raises(SystemExit):
        selqa_run.main(common + ["--resume", str(run_dir), "--limit", "2"])


# ------------------------------------------------------------------ guards in the runner

def test_checkpoint_without_weights_is_refused(tmp_path):
    import selqa_run
    with pytest.raises(SystemExit, match="no weights"):
        selqa_run.check_selector_checkpoint(tmp_path, allow_mismatch=False)


def test_checkpoint_must_match_the_committed_eval_metrics(tmp_path, monkeypatch):
    import selqa_run
    ported = tmp_path / "ported"
    ported.mkdir()
    (ported / "task_selector_eval_metrics.json").write_text(json.dumps({"checkpoint_id": "task_selector_ep4_best"}))
    monkeypatch.setattr(C, "PORTED_ISHAAN", ported)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model.safetensors").write_bytes(b"weights")
    (ckpt / "eval_metrics.json").write_text(json.dumps({"checkpoint_id": "hybrid"}))
    with pytest.raises(SystemExit, match="differs"):
        selqa_run.check_selector_checkpoint(ckpt, allow_mismatch=False)
    (ckpt / "eval_metrics.json").write_text(json.dumps({"checkpoint_id": "task_selector_ep4_best"}))
    info = selqa_run.check_selector_checkpoint(ckpt, allow_mismatch=False)
    assert info["eval_metrics_matches_fb933ed"] is True and "model.safetensors" in info["weights_sha256"]


def test_reader_path_must_be_the_pinned_snapshot(tmp_path):
    import selqa_run
    with pytest.raises(SystemExit, match="pinned|snapshot"):
        selqa_run.QwenReader(tmp_path / "main")


def test_real_run_refuses_other_data(tmp_path):
    import selqa_run
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({**{k: v for k, v in RECORDS[0].items() if k != "index"}}) + "\n")
    with pytest.raises(SystemExit, match="SHA-256"):
        selqa_run.main(["--data", str(data), "--allow-dirty", "--out-root", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
