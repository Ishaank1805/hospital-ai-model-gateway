"""Shared pieces of the disclosure-menu study (docs/prereg_menu.md).

The study asks, for each kind of question clinicians ask about a patient, which model should answer
and how much of the record it must be sent. This module holds what every stage shares: the question
types, the grounding score, the reader registry, the inference engines and the statistics. Nothing
here needs a GPU unless an engine is loaded; tests/test_menu.py checks the rest on a laptop.
"""
from __future__ import annotations

import collections
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import calib_common as K
import selqa_common as C

# ---- Pre-registered settings (docs/prereg_menu.md); change only before a full run ---------------------
QTYPES: Dict[str, str] = {
    "Question Answering": "patient_fact",
    "Temporal Information Extraction": "timeline",
    "Relation Extraction": "relation",
    "Abbreviation Expansion": "terminology",
}
QTYPE_ORDER: Tuple[str, ...] = ("patient_fact", "timeline", "relation", "terminology")
RECORD_QTYPES: Tuple[str, ...] = ("patient_fact", "timeline", "relation")
FULL = None                                   # the whole note, exactly as written
GRID: Tuple[Optional[float], ...] = (FULL, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
FIXED_CUTS: Tuple[float, ...] = (0.3, 0.5, 0.7)
QUALITY_TARGET = 0.02                         # average F1 lost, against the reference
DEGRADATION_DROP = 0.25
DEGRADATION_TARGET = 0.10
NECESSITY_DROP = 0.10                         # a sentence is needed if removing it costs this much F1
DELTA = 0.05
SEED = 20261107
BAND_MAIN = (C.TRAINING_ID_MAX + 1, 110000)   # calibration and test patients
BAND_SHIFT = (110001, 10 ** 12)               # the shifted population for Step 4
MENU_LOCK = C.REPO_ROOT / "data" / "menu_sets.lock.json"
LOCAL_MAX_PARAMS_B = 8.0                      # default: models up to 8B can run inside a hospital
# --------------------------------------------------------------------------------------------------------

READERS: Dict[str, Dict] = {
    "qwen2.5-0.5b": {"hf": "Qwen/Qwen2.5-0.5B-Instruct", "family": "qwen2.5", "params_b": 0.5},
    "qwen2.5-1.5b": {"hf": "Qwen/Qwen2.5-1.5B-Instruct", "family": "qwen2.5", "params_b": 1.5},
    "qwen2.5-3b": {"hf": "Qwen/Qwen2.5-3B-Instruct", "family": "qwen2.5", "params_b": 3.0,
                   "revision": C.READER_REVISION},
    "qwen2.5-7b": {"hf": "Qwen/Qwen2.5-7B-Instruct", "family": "qwen2.5", "params_b": 7.0},
    "qwen2.5-14b": {"hf": "Qwen/Qwen2.5-14B-Instruct", "family": "qwen2.5", "params_b": 14.0},
    "qwen2.5-32b-awq": {"hf": "Qwen/Qwen2.5-32B-Instruct-AWQ", "family": "qwen2.5", "params_b": 32.0, "quant": "awq"},
    "llama3.2-1b": {"hf": "meta-llama/Llama-3.2-1B-Instruct", "family": "llama3", "params_b": 1.2},
    "llama3.2-3b": {"hf": "meta-llama/Llama-3.2-3B-Instruct", "family": "llama3", "params_b": 3.2},
    "llama3.1-8b": {"hf": "meta-llama/Llama-3.1-8B-Instruct", "family": "llama3", "params_b": 8.0},
    # Step 3 reference only: hosted by Groq, reads synthetic notes only, answers the whole note (every set) and
    # the fixed cut 0.5 (test set), not every cut, so it is the yardstick and not a menu candidate.
    "gpt-oss-120b": {"api": "groq", "model": "openai/gpt-oss-120b", "family": "gpt-oss", "params_b": 120.0, "hosted": True},
}
PRIMARY_FAMILY = "qwen2.5"
REPLICATION_FAMILY = "llama3"
MECHANISM_READERS: Tuple[str, ...] = ("qwen2.5-1.5b", "qwen2.5-7b", "qwen2.5-14b")
STRENGTH_RANK = {name: spec["params_b"] for name, spec in READERS.items()}
DEFAULT_REFERENCE = "gpt-oss-120b"            # Step 3's reference, reading the whole note
FALLBACK_REFERENCES: Tuple[str, ...] = ("qwen2.5-32b-awq", "qwen2.5-14b")
REFERENCE_SCOPE = (("calibration", "full"), ("test", "full"), ("shift", "full"), ("test", "0.5"))
GROQ_SETTINGS = {"reasoning_effort": "low", "include_reasoning": False, "temperature": 0.0,
                 "max_completion_tokens": 1024}
# Groq's API sits behind Cloudflare, which rejects Python's default "Python-urllib/x.y" agent (error 1010).
USER_AGENT = "hospital-ai-model-gateway-menu/1.0"

_STOP = set("""the and for with was were this that from are has had have been not but its his her their they them
which who whom also into over than then there these those what when where while will would could should may might
can did does done being any all per via upon after before during patient patients""".split())


def qtype_of(task: str) -> Optional[str]:
    return QTYPES.get(task)


def grounding(answer: str, note: str) -> Optional[float]:
    """Share of the answer's content words (3+ characters, not stop words) that appear in the note.
    None when the answer has no content words."""
    words = {w for w in re.findall(r"[a-z0-9]+", answer.lower()) if len(w) >= 3 and w not in _STOP}
    if not words:
        return None
    note_words = set(re.findall(r"[a-z0-9]+", note.lower()))
    return len(words & note_words) / len(words)


def tau_label(tau: Optional[float]) -> str:
    return "full" if tau is None else f"{tau:.1f}"


# ---- engines ---------------------------------------------------------------------------------------

def chat_messages(context: str, question: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": C.SYSTEM_PROMPT}, {"role": "user", "content": C.build_prompt(context, question)}]


class StubEngine:
    """Dry runs only. A larger 'model' reads further into the context, so the plumbing sees structure."""

    def __init__(self, reader: str):
        params = READERS[reader]["params_b"]
        self.words = int(5 + 2 * params)
        self.identity = {"engine": "stub", "reader": reader, "revision": None}

    def answer_batch(self, items: Sequence[Tuple[str, str]]) -> List[Dict]:
        out = []
        for question, context in items:
            words = context.split()[: self.words]
            out.append({"answer": " ".join(words), "output_tokens": len(words)})
        return out


class HFEngine:
    """Hugging Face transformers, greedy, batched with left padding."""

    def __init__(self, reader: str, model_path: Optional[str] = None, batch_size: int = 16, awq_loader: str = "transformers"):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        spec = READERS[reader]
        source = model_path or spec["hf"]
        kwargs = {"local_files_only": True} if model_path else ({"revision": spec["revision"]} if spec.get("revision") else {})
        self.torch, self.batch_size = torch, batch_size
        self.tok = AutoTokenizer.from_pretrained(source, **kwargs)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cuda = torch.cuda.is_available()
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
        # AWQ models: the loader is chosen explicitly and recorded, never switched silently, because two
        # loaders can give different answers. "transformers" is the code the full run was scored with.
        loader = awq_loader if spec.get("quant") == "awq" else "transformers"
        if loader == "autoawq":
            from awq import AutoAWQForCausalLM
            awq_model = AutoAWQForCausalLM.from_quantized(source, fuse_layers=False)
            self.model = getattr(awq_model, "model", awq_model)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, device_map="auto" if cuda else None, **kwargs)
        self.model.eval()
        self.identity = {"engine": "hf", "reader": reader, "source": spec["hf"], "loader": loader,
                         "revision": getattr(self.model.config, "_commit_hash", None) or spec.get("revision"),
                         "dtype": str(dtype).replace("torch.", ""), "transformers": transformers.__version__,
                         "torch": torch.__version__,
                         "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else []}

    def answer_batch(self, items: Sequence[Tuple[str, str]]) -> List[Dict]:
        out: List[Dict] = []
        for start in range(0, len(items), self.batch_size):
            chunk = items[start:start + self.batch_size]
            texts = [self.tok.apply_chat_template(chat_messages(c, q), tokenize=False, add_generation_prompt=True)
                     for q, c in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=C.MAX_NEW_TOKENS, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for row in new:
                ids = [t for t in row.tolist() if t != self.tok.pad_token_id]
                out.append({"answer": self.tok.decode(ids, skip_special_tokens=True).strip(), "output_tokens": len(ids)})
        return out


class VLLMEngine:
    """vLLM, greedy (temperature 0). Faster than HFEngine; needed for the 4-bit 32B model."""

    def __init__(self, reader: str, model_path: Optional[str] = None, tensor_parallel: int = 1):
        import vllm
        from vllm import LLM, SamplingParams

        spec = READERS[reader]
        source = model_path or spec["hf"]
        extra = {"revision": spec["revision"]} if (spec.get("revision") and not model_path) else {}
        if spec.get("quant"):
            extra["quantization"] = spec["quant"]
        self.llm = LLM(model=source, tensor_parallel_size=tensor_parallel, gpu_memory_utilization=0.9,
                       max_model_len=8192, **extra)
        self.tok = self.llm.get_tokenizer()
        self.params = SamplingParams(temperature=0.0, max_tokens=C.MAX_NEW_TOKENS)
        self.identity = {"engine": "vllm", "reader": reader, "source": spec["hf"],
                         "revision": spec.get("revision") or _snapshot_revision(source), "vllm": vllm.__version__,
                         "tensor_parallel": tensor_parallel}

    def answer_batch(self, items: Sequence[Tuple[str, str]]) -> List[Dict]:
        prompts = [self.tok.apply_chat_template(chat_messages(c, q), tokenize=False, add_generation_prompt=True)
                   for q, c in items]
        outs = self.llm.generate(prompts, self.params, use_tqdm=False)
        return [{"answer": o.outputs[0].text.strip(), "output_tokens": len(o.outputs[0].token_ids)} for o in outs]


def _snapshot_revision(source: str) -> Optional[str]:
    try:
        from huggingface_hub import model_info
        return model_info(source).sha
    except Exception:  # offline, or a local path
        return None


class GroqEngine:
    """gpt-oss-120b hosted by Groq (OpenAI-compatible chat API). Synthetic notes only: the project's data
    rules forbid sending real patient text to a hosted model. Reasoning is low effort and hidden; the final
    answer is cut to the same 100 tokens the open models may write. Needs GROQ_API_KEY. Paces itself to
    the plan's requests and tokens per minute; on a long retry-after (the daily cap) it stops, and the
    same command resumes later."""

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, reader: str, truncate, truncation_note: str, requests_per_minute: int = 30,
                 tokens_per_minute: int = 8000, settings: Optional[Dict] = None):
        self.key = os.environ.get("GROQ_API_KEY")
        if not self.key:
            raise SystemExit("set GROQ_API_KEY to use the gpt-oss-120b reader")
        self.model = READERS[reader]["model"]
        self.settings = dict(GROQ_SETTINGS, **(settings or {}))
        self.truncate, self.rpm, self.tpm = truncate, requests_per_minute, tokens_per_minute
        self.window: collections.deque = collections.deque()
        self.identity = {"engine": "groq", "reader": reader, "model": self.model, "revision": None,
                         "truncation": truncation_note, "user_agent": USER_AGENT, **self.settings}

    def payload(self, question: str, context: str) -> Dict:
        return {"model": self.model, "messages": chat_messages(context, question), **self.settings}

    def _wait_for_budget(self, estimate: int) -> None:
        while True:
            now = time.time()
            while self.window and now - self.window[0][0] > 60:
                self.window.popleft()
            if len(self.window) < self.rpm and sum(t for _, t in self.window) + estimate <= self.tpm:
                return
            time.sleep(max(0.5, 60 - (now - self.window[0][0]) + 0.1) if self.window else 0.5)

    def _call(self, question: str, context: str) -> Dict:
        body = json.dumps(self.payload(question, context)).encode()
        estimate = len(body) // 4 + 300
        delay = 2.0
        for attempt in range(8):
            self._wait_for_budget(estimate)
            req = urllib.request.Request(self.URL, data=body, headers={"Authorization": f"Bearer {self.key}",
                                                                      "Content-Type": "application/json",
                                                                      "User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read())
            except urllib.error.HTTPError as err:
                if err.code == 429:
                    wait = float(err.headers.get("retry-after") or delay)
                    if wait > 600:
                        raise SystemExit(f"Groq rate limit: retry after {wait:.0f} s, most likely the daily cap. "
                                         "Run the same command again later; it resumes where it stopped.")
                    self.window.append((time.time(), estimate))
                    time.sleep(wait)
                    delay = min(delay * 2, 120)
                    continue
                if err.code in (500, 502, 503, 504) and attempt < 7:
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise SystemExit(f"Groq API error {err.code}: {err.read()[:300]!r}")
            except urllib.error.URLError as err:
                if attempt < 7:
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise SystemExit(f"Groq API unreachable: {err}")
            usage = data.get("usage") or {}
            self.window.append((time.time(), int(usage.get("total_tokens") or estimate)))
            if data.get("model"):
                self.identity["served_model"] = data["model"]
            choice = (data.get("choices") or [{}])[0]
            text = ((choice.get("message") or {}).get("content") or "").strip()
            return {"answer": self.truncate(text), "output_tokens": int(usage.get("completion_tokens") or 0),
                    "finish_reason": choice.get("finish_reason")}
        raise SystemExit("Groq API: too many retries")

    def answer_batch(self, items: Sequence[Tuple[str, str]]) -> List[Dict]:
        return [self._call(q, c) for q, c in items]


def answer_truncator(tokenizer_path: Optional[str] = None):
    """Cut a hosted model's answer to the open models' cap, MAX_NEW_TOKENS Qwen2.5-3B tokens."""
    try:
        from transformers import AutoTokenizer

        tok = (AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True) if tokenizer_path
               else AutoTokenizer.from_pretrained(C.READER_ID, revision=C.READER_REVISION))
    except Exception as err:  # no transformers or no tokenizer: refuse rather than silently change the cap
        raise SystemExit(f"cannot load the Qwen2.5-3B tokenizer to cap answers: {err}")

    def truncate(text: str) -> str:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= C.MAX_NEW_TOKENS else tok.decode(ids[:C.MAX_NEW_TOKENS]).strip()
    return truncate, f"first {C.MAX_NEW_TOKENS} tokens of {C.READER_ID}@{C.READER_REVISION[:8]}"


AWQ_LOADERS = ("transformers", "autoawq")
CONTROL_READER = "qwen2.5-0.5b"   # recheck control: one session, one machine, answer file never edited
RECHECK_SAMPLE = 200
RECHECK_MAX_EXACT_GAP = 0.10      # accepted if exact-match rate is at most this far below the control's ...
RECHECK_MIN_SIMILARITY = 0.90     # ... and the mean F1 between stored and new answers is at least this


def make_engine(reader: str, engine: str, dry_run: bool, model_path: Optional[str] = None, batch_size: int = 16,
                tensor_parallel: int = 1, tokenizer_path: Optional[str] = None, requests_per_minute: int = 30,
                tokens_per_minute: int = 8000, awq_loader: str = "transformers"):
    if reader not in READERS:
        raise SystemExit(f"unknown reader {reader!r}; choose from {sorted(READERS)}")
    if awq_loader not in AWQ_LOADERS:
        raise SystemExit(f"unknown AWQ loader {awq_loader!r}; choose from {AWQ_LOADERS}")
    if dry_run:
        return StubEngine(reader)
    if READERS[reader].get("api") == "groq":
        if not os.environ.get("GROQ_API_KEY"):
            raise SystemExit("set GROQ_API_KEY to use the gpt-oss-120b reader")
        truncate, note = answer_truncator(tokenizer_path)
        return GroqEngine(reader, truncate, note, requests_per_minute, tokens_per_minute)
    if engine == "vllm":
        return VLLMEngine(reader, model_path, tensor_parallel)
    if engine == "hf":
        return HFEngine(reader, model_path, batch_size, awq_loader)
    raise SystemExit(f"unknown engine {engine!r}")


# ---- statistics ------------------------------------------------------------------------------------

def mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def bootstrap(stat, n: int, resamples: int = 2000, seed: int = SEED) -> Tuple[float, float]:
    """Percentile 95% interval of stat(indices) over resamples of range(n)."""
    rng = random.Random(seed)
    values = sorted(stat([rng.randrange(n) for _ in range(n)]) for _ in range(resamples))
    return values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]


def necessary_disclosure(per_patient: Sequence[Dict], target: float = QUALITY_TARGET) -> Optional[float]:
    """Smallest mean share sent among cuts whose mean loss is within target. per_patient rows map each
    cut label to (loss, share). The full note always qualifies (loss 0, share 1)."""
    if not per_patient:
        return None
    best = 1.0
    for label in per_patient[0]:
        losses = [row[label][0] for row in per_patient]
        shares = [row[label][1] for row in per_patient]
        if sum(losses) / len(losses) <= target:
            best = min(best, sum(shares) / len(shares))
    return best


def ols(X: Sequence[Sequence[float]], y: Sequence[float]) -> List[float]:
    import numpy as np

    coef, *_ = np.linalg.lstsq(np.asarray(X, dtype=float), np.asarray(y, dtype=float), rcond=None)
    return [float(c) for c in coef]


def cluster_bootstrap_ols(rows: Sequence[Dict], design, target_index: int, cluster_key: str = "patient_id",
                          resamples: int = 1000, seed: int = SEED) -> Dict:
    """OLS fit plus a 95% interval for one coefficient, resampling whole clusters (patients)."""
    import numpy as np

    X = np.asarray([design(r) for r in rows], dtype=float)
    y = np.asarray([r["loss"] for r in rows], dtype=float)
    keys = sorted({r[cluster_key] for r in rows})
    position = {k: i for i, k in enumerate(keys)}
    members: List[List[int]] = [[] for _ in keys]
    for i, r in enumerate(rows):
        members[position[r[cluster_key]]].append(i)
    members_arr = [np.asarray(m) for m in members]
    estimate, *_ = np.linalg.lstsq(X, y, rcond=None)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        idx = np.concatenate([members_arr[k] for k in rng.integers(0, len(keys), size=len(keys))])
        coef, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        draws.append(coef[target_index])
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"coef": [float(c) for c in estimate], "estimate": float(estimate[target_index]), "ci_low": float(low),
            "ci_high": float(high), "n_rows": len(rows), "n_clusters": len(keys)}


def pvalues(drops: Sequence[float], level: float) -> Dict:
    """Valid p-values for 'this cut loses more than the target against the reference', on one set of
    patients: the average F1 drop (betting test) and the share of answers that degrade (Hoeffding-Bentkus).
    A cut is certified only if both are rejected."""
    p_quality = K.pvalue("wsr", [(d + 1) / 2 for d in drops], (QUALITY_TARGET + 1) / 2, level)
    p_degrade = K.pvalue("hb", [1.0 if d > DEGRADATION_DROP else 0.0 for d in drops], DEGRADATION_TARGET, level)
    return {"p_quality": p_quality, "p_degradation": p_degrade, "p": max(p_quality, p_degrade)}


SELECTION_SHARE = 1 / 3   # of each type's calibration patients, used only to order the candidates
