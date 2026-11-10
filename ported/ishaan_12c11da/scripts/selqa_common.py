"""Shared code for the selector downstream-QA experiment ("selqa300").

Pre-registration: docs/prereg_selector_qa_300.md. Nothing here needs a GPU or model weights, so
tests/test_selqa.py checks all of it on a laptop.

Copied, unchanged apart from layout, so the original-metric numbers stay comparable with the
100-patient run (source hashes in ported/PROVENANCE.md):
- SYSTEM_PROMPT, build_prompt, legacy_metrics: ishaan@fb933ed experiments/evaluate_downstream_qa.py
- legacy_token_estimate: ishaan@fb933ed src/routing/joint_policy.py (estimate_tokens)
- split_sentences: the sentence rule inside ishaan@fb933ed src/selector/model.py (select_evidence),
  so the random and lead baselines draw from the same sentences the selector ranks.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import os
import random
import re
import string
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
PORTED_ISHAAN = REPO_ROOT / "ported" / "ishaan_fb933ed"
PORTED_ANIVARTH = REPO_ROOT / "ported" / "anivarth_6060835"
DEFAULT_DATA = REPO_ROOT / "data" / "selector_test.jsonl"
DEFAULT_OUT_ROOT = REPO_ROOT / "reports" / "selqa300"

# Pinned inputs. A real run refuses to start if these don't match.
DATA_SHA256 = "96840ce02c138146631a37065486b80c083be789b3b3914cd064aa914a0f63a4"  # ishaan@fb933ed data/selector_test.jsonl
N_PATIENTS = 300
READER_ID = "Qwen/Qwen2.5-3B-Instruct"
READER_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"

FRESH_LOCK = REPO_ROOT / "data" / "fresh_sets.lock.json"
USED_IDS = REPO_ROOT / "data" / "selector_used_patient_ids.txt"
TEST_SETS = ("original", "fresh")
# Patient-ID bands for the descriptive breakdowns (docs/prereg_fresh_sets.md). 21,096 is the largest
# patient id in the selector's training, validation and test files at ishaan@fb933ed.
TRAINING_ID_MAX = 21096
ID_BANDS: Tuple[Tuple[int, int, str], ...] = (
    (0, TRAINING_ID_MAX, "IDs up to 21,096 (training range)"),
    (TRAINING_ID_MAX + 1, 60000, "IDs 21,097 to 60,000"),
    (60001, 110000, "IDs 60,001 to 110,000"),
    (110001, 10 ** 12, "IDs above 110,000"),
)


def id_band(patient_id: str) -> str:
    try:
        pid = int(patient_id)
    except (TypeError, ValueError):
        return "other"
    for low, high, label in ID_BANDS:
        if low <= pid <= high:
            return label
    return "other"


def pinned_test_set(name: str) -> Dict:
    """The test set a verdict may be given on: the original 300 patients, or the fresh set whose hash
    the committed lock file records (written by scripts/calib_build_set.py)."""
    if name == "original":
        return {"name": "original", "path": str(DEFAULT_DATA), "sha256": DATA_SHA256, "patients": N_PATIENTS}
    if name == "fresh":
        if not FRESH_LOCK.exists():
            raise SystemExit(f"missing {FRESH_LOCK}: build the fresh sets first (scripts/calib_build_set.py ... --lock)")
        lock = json.loads(FRESH_LOCK.read_text())["sets"]["test"]
        return {"name": "fresh", "path": str(REPO_ROOT / lock["path"]), "sha256": lock["sha256"], "patients": lock["patients"]}
    raise SystemExit(f"unknown test set {name!r}; choose from {TEST_SETS}")


def fresh_calibration() -> Dict:
    if not FRESH_LOCK.exists():
        raise SystemExit(f"missing {FRESH_LOCK}")
    lock = json.loads(FRESH_LOCK.read_text())["sets"]["calibration"]
    return {"path": str(REPO_ROOT / lock["path"]), "sha256": lock["sha256"], "patients": lock["patients"]}


# Selector checkpoints a run may use (docs/prereg_retrain_wide.md). "original" is the ishaan@fb933ed
# checkpoint, identified by its committed eval_metrics.json; a retrained one is identified by the weight
# hashes in data/selector_checkpoint_<variant>.lock.json, written by scripts/retrain_selector.py.
SELECTORS = ("original", "wide", "narrow")
WIDE_LOCK = REPO_ROOT / "data" / "wide_sets.lock.json"
NARROW_TRAIN_SHA256 = "52bf44bdedbde718ad760daa9a7b77131cad345ca764658184588a0b03c33b0b"  # fb933ed data/selector_train.jsonl
NARROW_VAL_SHA256 = "706e514d0fa00bee8ec6b04f09c843a50624d2169c43529fdc77defd20ec0fd4"    # fb933ed data/selector_val.jsonl


def selector_lock_path(variant: str) -> Path:
    if variant not in SELECTORS or variant == "original":
        raise SystemExit(f"no lock file for selector {variant!r}")
    return REPO_ROOT / "data" / f"selector_checkpoint_{variant}.lock.json"


# Settings of the original 100-patient run, unchanged.
MAX_NEW_TOKENS = 100
SELECTOR_THRESHOLD = 0.5
EMPTY_PLACEHOLDER = "[NO TASK EVIDENCE IDENTIFIED]"

CONDITIONS: Tuple[str, ...] = (
    "full_note",
    "section_minimizer",
    "pubmedbert_selector",
    "random_matched",
    "lead_matched",
    "laya_tuned",
    "laya_base",
)
LAYA_CONDITIONS: Tuple[str, ...] = ("laya_tuned", "laya_base")
MATCHED_CONDITIONS: Tuple[str, ...] = ("random_matched", "lead_matched")
BASELINE_SEED = 20261105
REPEAT_CHECK_PAIRS = 30
LAYA_MIN_SHINGLE_COVERAGE = 0.9

SYSTEM_PROMPT = "You are a precise clinical documentation assistant. Answer the question based strictly on the provided documentation. Keep the answer concise and accurate."


def build_prompt(context: str, question: str) -> str:
    return (
        f"You are a clinical documentation assistant. Answer the question based strictly on the provided clinical notes.\n"
        f"Keep the answer concise and clinically accurate.\n\n"
        f"Clinical Documentation:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


# ---------------------------------------------------------------- answer metrics

def _key_terms(text: str) -> set:
    return set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", text.lower()))


def legacy_metrics(pred_answer: str, gold_answer: str) -> Dict[str, float]:
    """The original run's token metrics, quirks included: set overlap over repeated-token lengths."""
    pred_clean = pred_answer.strip().lower()
    gold_clean = gold_answer.strip().lower()
    pred_tokens = re.findall(r"\b\w+\b", pred_clean)
    gold_tokens = re.findall(r"\b\w+\b", gold_clean)
    common = set(pred_tokens) & set(gold_tokens)
    p_len, g_len = len(pred_tokens), len(gold_tokens)
    if p_len == 0 or g_len == 0:
        prec, rec, f1 = 0.0, 0.0, 0.0
    else:
        prec = len(common) / p_len
        rec = len(common) / g_len
        f1 = (2 * prec * rec) / max(prec + rec, 1e-6)
    gold_entities = _key_terms(gold_answer)
    pred_entities = _key_terms(pred_answer)
    ent_rec = len(gold_entities & pred_entities) / len(gold_entities) if gold_entities else 1.0
    return {
        "legacy_precision": round(prec, 4),
        "legacy_recall": round(rec, 4),
        "legacy_f1": round(f1, 4),
        "entity_recall": round(ent_rec, 4),
    }


def normalize_answer(text: str) -> str:
    """SQuAD normalization: lower-case, drop punctuation, drop articles, collapse whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def squad_f1(pred_answer: str, gold_answer: str) -> float:
    pred = normalize_answer(pred_answer).split()
    gold = normalize_answer(gold_answer).split()
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    same = sum((collections.Counter(pred) & collections.Counter(gold)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(gold)
    return 2 * precision * recall / (precision + recall)


_ROUGE_SCORER = None


def rouge_scores(pred_answer: str, gold_answer: str) -> Dict[str, Optional[float]]:
    global _ROUGE_SCORER
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return {"rouge1": None, "rougeL": None}
    if _ROUGE_SCORER is None:
        _ROUGE_SCORER = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    scores = _ROUGE_SCORER.score(gold_answer.strip().lower(), pred_answer.strip().lower())
    return {"rouge1": round(scores["rouge1"].fmeasure, 4), "rougeL": round(scores["rougeL"].fmeasure, 4)}


def score_answer(pred_answer: str, gold_answer: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"squad_f1": round(squad_f1(pred_answer, gold_answer), 4)}
    out.update(legacy_metrics(pred_answer, gold_answer))
    out.update(rouge_scores(pred_answer, gold_answer))
    return out


def legacy_token_estimate(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.33))


def legacy_reduction_pct(full_text: str, context: str) -> float:
    full, ctx = legacy_token_estimate(full_text), legacy_token_estimate(context)
    return round(max(0.0, (full - ctx) / max(1, full)) * 100.0, 2)


# ---------------------------------------------------------------- sentences and matched baselines

_BOUNDARY = re.compile(r"\n+|(?:(?<=[.!?])(?<!\d\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bvs\.)\s+(?=[A-Z0-9\[]))")


def _sentence_from_chunk(note: str, start: int, chunk: str) -> Optional[Tuple[int, int, str]]:
    left = len(chunk) - len(chunk.lstrip())
    right = len(chunk.rstrip())
    if right > left:
        s, e = start + left, start + right
        text = note[s:e]
        if len(text.strip()) >= 8:
            return (s, e, text)
    return None


def split_sentences(note: str) -> List[Tuple[int, int, str]]:
    """(start, end, text) for each candidate sentence, exactly as the selector splits the note."""
    out: List[Tuple[int, int, str]] = []
    last_end = 0
    for match in _BOUNDARY.finditer(note):
        found = _sentence_from_chunk(note, last_end, note[last_end:match.start()])
        if found:
            out.append(found)
        last_end = match.end()
    if last_end < len(note):
        found = _sentence_from_chunk(note, last_end, note[last_end:])
        if found:
            out.append(found)
    return out


def _join(note: str, sentences: Sequence[Tuple[int, int, str]], chosen: Sequence[int]) -> str:
    """Join chosen sentences in source order with newlines, as the selector does."""
    chunks = [note[sentences[i][0]:sentences[i][1]].strip() for i in sorted(chosen)]
    return "\n".join(chunk for chunk in chunks if chunk)


def _fill_to_nearest(note: str, order: Sequence[int], sentences: Sequence[Tuple[int, int, str]],
                     target_tokens: int, count_tokens: Callable[[str], int], prefix_only: bool) -> Dict:
    """Match a context to target_tokens, rounding to the nearest length.

    Walk `order`, adding every sentence that keeps the context within the target (prefix_only: stop
    at the first that doesn't). Then, of the sentences left out, add the one that overshoots least if
    that lands closer to the target. So lengths match on average instead of always falling short,
    which would hand the selector an unfair advantage. At least one sentence is kept, as the selector
    always keeps one.
    """
    if target_tokens <= 0 or not sentences:
        return {"context": EMPTY_PLACEHOLDER, "n_sentences": 0, "tokens": 0, "is_empty": True, "over_target": False}
    chosen: List[int] = []
    current = 0
    passing: List[int] = []
    for i in order:
        trial = sorted(chosen + [i])
        tokens = count_tokens(_join(note, sentences, trial))
        if tokens <= target_tokens:
            chosen, current = trial, tokens
            if tokens == target_tokens:
                break
        else:
            passing.append(i)
            if prefix_only:
                break
    if current < target_tokens and passing:
        best_tokens, best_trial = min((count_tokens(_join(note, sentences, sorted(chosen + [i]))), sorted(chosen + [i]))
                                      for i in passing)
        if not chosen or best_tokens - target_tokens < target_tokens - current:
            chosen, current = best_trial, best_tokens
    text = _join(note, sentences, chosen)
    return {"context": text, "n_sentences": len(chosen), "tokens": current,
            "is_empty": False, "over_target": current > target_tokens}


def patient_rng(patient_id: str, salt: str) -> random.Random:
    digest = hashlib.sha256(f"{BASELINE_SEED}:{salt}:{patient_id}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def random_matched(note: str, patient_id: str, target_tokens: int, count_tokens: Callable[[str], int]) -> Dict:
    """Whole sentences in a random order (seeded per patient), shown in source order, matched to target_tokens."""
    sentences = split_sentences(note)
    order = list(range(len(sentences)))
    patient_rng(patient_id, "random_matched").shuffle(order)
    return _fill_to_nearest(note, order, sentences, target_tokens, count_tokens, prefix_only=False)


def lead_matched(note: str, target_tokens: int, count_tokens: Callable[[str], int]) -> Dict:
    """The note's first sentences, matched to target_tokens."""
    sentences = split_sentences(note)
    return _fill_to_nearest(note, list(range(len(sentences))), sentences, target_tokens, count_tokens,
                            prefix_only=True)


# ---------------------------------------------------------------- statistics and verdicts

def paired_bootstrap(diffs: Sequence[float], strata: Sequence[str], n_resamples: int, seed: int) -> Dict:
    """Percentile 95% interval for the mean paired difference, resampling patients within each stratum."""
    import numpy as np

    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        raise ValueError("no paired observations")
    if len(strata) != d.size:
        raise ValueError("strata and diffs differ in length")
    groups: Dict[str, List[int]] = collections.defaultdict(list)
    for i, key in enumerate(strata):
        groups[key].append(i)
    rng = np.random.default_rng(seed)
    totals = np.zeros(n_resamples)
    for key in sorted(groups):
        idx = np.asarray(groups[key])
        picks = rng.integers(0, idx.size, size=(n_resamples, idx.size))
        totals += d[idx][picks].sum(axis=1)
    low, high = np.percentile(totals / d.size, [2.5, 97.5])
    return {"mean_diff": float(d.mean()), "ci_low": float(low), "ci_high": float(high),
            "n": int(d.size), "resamples": int(n_resamples)}


def verdict_noninferiority(ci_low: float, ci_high: float, margin: float) -> str:
    if ci_low > 0:
        return "BETTER"
    if ci_low > -margin:
        return "NON-INFERIOR"
    if ci_high < -margin:
        return "WORSE"
    return "INCONCLUSIVE"


def verdict_superiority(ci_low: float, ci_high: float) -> str:
    if ci_low > 0:
        return "BETTER"
    if ci_high < 0:
        return "WORSE"
    return "NO DIFFERENCE SHOWN"


# ---------------------------------------------------------------- files

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> List[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json_new(path: Path, obj) -> None:
    """Write JSON, refusing to replace an existing file (results are never overwritten)."""
    with open(path, "x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_module(name: str, path: Path):
    if not path.exists():
        raise SystemExit(f"missing {path}: run scripts/selqa_import.sh first")
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_records(path: Path) -> List[dict]:
    records = read_jsonl(path)
    for i, rec in enumerate(records):
        rec["patient_id"] = str(rec["patient_id"])
        rec["index"] = i
    ids = [r["patient_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: duplicate patient ids")
    return records


def _shingles(text: str, k: int = 5) -> set:
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def shingle_coverage(selection: str, note: str) -> float:
    """Share of the selection's 5-word sequences that also occur in the note."""
    sel = _shingles(selection)
    if not sel:
        return 1.0
    note_words = " ".join(re.findall(r"\w+", note.lower()))
    return sum(1 for s in sel if s in note_words) / len(sel)


def load_laya_selections(path: Path, records: Sequence[dict], data_sha256: Optional[str]) -> Tuple[Dict[str, str], Dict]:
    """Per-patient Laya selection text from one of Anivarth's *_test_full.json reports.

    Accepted if the report was made from the same data file (same SHA-256), or, if the hash differs,
    if every patient's selection is made of text that occurs in that patient's note.
    """
    with open(path, encoding="utf-8") as f:
        report = json.load(f)
    if not report.get("complete", True):
        raise SystemExit(f"{path}: the Laya run is marked incomplete")
    by_patient: Dict[str, str] = {}
    for row in report.get("rows", []):
        if row.get("method") != "laya":
            continue
        pid = str(row["patient_id"])
        if pid in by_patient:
            raise SystemExit(f"{path}: patient {pid} appears twice")
        by_patient[pid] = (row.get("selection") or {}).get("text") or ""
    missing = [r["patient_id"] for r in records if r["patient_id"] not in by_patient]
    if missing:
        raise SystemExit(f"{path}: no Laya selection for {len(missing)} patients (first: {missing[:3]}); "
                         "use --skip-laya and note the deviation")
    report_sha = (report.get("manifest") or {}).get("dataset_sha256")
    check = {"report_dataset_sha256": report_sha, "hash_matches": data_sha256 is not None and report_sha == data_sha256}
    if data_sha256 is not None and not check["hash_matches"]:
        low = [(r["patient_id"], shingle_coverage(by_patient[r["patient_id"]], r["note"])) for r in records]
        bad = [(pid, round(c, 3)) for pid, c in low if c < LAYA_MIN_SHINGLE_COVERAGE]
        if bad:
            raise SystemExit(f"{path}: made from a different data file and {len(bad)} selections don't match "
                             f"the notes (first: {bad[:3]}); use --skip-laya and note the deviation")
        check["content_check"] = "passed: every selection occurs in its note"
    return {r["patient_id"]: by_patient[r["patient_id"]] for r in records}, check
