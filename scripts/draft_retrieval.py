"""Draft-conditioned disclosure on LongHealth (docs/prereg_draft_retrieval.md).

  python scripts/draft_retrieval.py fp16check   # stage 0: fp16 vs fp32 for both models
  python scripts/draft_retrieval.py main        # the study; DTYPE_LOCAL / DTYPE_CLOUD pick the precision
  add --dry to run end to end with a stub engine on CPU (no models).

Every generation is appended to <out>/<stage>.jsonl as it is made, so a rerun of the same commit resumes.
"""
import argparse, json, math, os, random, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
import lh_common as L  # noqa: E402
import menu_common as M  # noqa: E402

# ---- pre-registered settings ---------------------------------------------------------------------------
LOCAL = os.environ.get("LOCAL_MODEL", str(Path.home() / "models/Qwen3.5-4B"))
CLOUD = os.environ.get("CLOUD_MODEL", "/share1/vikeshkansal/models/Qwen3.5-9B")
REVISIONS = {"Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc", "Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a"}
DATA = Path(os.environ.get("LH_DATA", ROOT / "data/external/longhealth/benchmark_v5.json"))
SHARES = (0.05, 0.1, 0.2)
PRIMARY = 0.1
ANSWER_TOKENS, DRAFT_TOKENS = 100, 80
SEED, RESAMPLES = 20261119, 2000
H2_MARGIN = -0.03
FP16_MAX_FLIPS = 3
PREFILL_CHUNK = 2048
DRAFT_SYSTEM = ("You assist a clinician inside the hospital. Read the patient's documents and list up to five short, "
                "specific candidate answers to the clinician's question, most likely first, one per line. Include "
                "plausible alternatives even if you are unsure. Do not explain.")
# ---------------------------------------------------------------------------------------------------------


class HF:
    def __init__(self, path, dtype):
        import torch, transformers
        self.torch = torch
        self.tok = transformers.AutoTokenizer.from_pretrained(path)
        # balanced: an even split leaves the most free memory per 11 GB card for long-prompt activations
        kw = dict(dtype=getattr(torch, dtype), device_map="balanced")
        try:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(path, **kw)
        except (ValueError, KeyError):
            self.model = transformers.AutoModelForImageTextToText.from_pretrained(path, **kw)
        self.model.eval()
        enc1 = lambda t: self.tok.encode(t, add_special_tokens=False)
        self.letter_ids = {l: {enc1(v)[0] for v in (l, " " + l) if len(enc1(v)) == 1} for l in "ABCDEF"}
        self.identity = {"path": path, "dtype": dtype, "class": type(self.model).__name__,
                         "devices": sorted({str(p.device) for p in self.model.parameters()}),
                         "torch": torch.__version__, "transformers": transformers.__version__,
                         "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}

    def __call__(self, messages, max_new_tokens, chunk=PREFILL_CHUNK):
        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                           return_tensors="pt", return_dict=True)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        ids, cache = enc["input_ids"], None
        try:
            with self.torch.inference_mode():
                # Prefill in chunks so full-attention layers never build a 13k x 13k score matrix on an 11 GB card.
                for s in range(0, ids.shape[1] - 1, chunk or ids.shape[1]):
                    e = min(s + (chunk or ids.shape[1]), ids.shape[1] - 1)
                    cache = self.model(input_ids=ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1).past_key_values
                out = self.model.generate(**enc, past_key_values=cache, max_new_tokens=max_new_tokens, do_sample=False,
                                          top_p=None, top_k=None, temperature=None, output_scores=True,
                                          output_logits=True, return_dict_in_generate=True)
        except self.torch.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            return {"text": "", "tokens": 0, "prompt_tokens": int(enc["input_ids"].shape[1]), "finite": True, "oom": True}
        new = out.sequences[0, enc["input_ids"].shape[1]:]
        finite = bool(self.torch.isfinite(out.scores[0]).all())
        text = self.tok.decode(new, skip_special_tokens=True).strip()
        # Probability of each option letter at the step that emitted the chosen letter (raw logits, softmax over vocab).
        probs, chosen = None, L.choice(text)
        for t, tid in enumerate(new.tolist()):
            if chosen and tid in self.letter_ids.get(chosen, ()):
                p = out.logits[t][0].float().softmax(-1)
                probs = {l: float(sum(p[i] for i in ids)) for l, ids in self.letter_ids.items()}
                break
        return {"text": text, "tokens": int(new.shape[0]), "prompt_tokens": int(enc["input_ids"].shape[1]),
                "finite": finite, "letter_probs": probs}


class Stub:
    """--dry: deterministic, format-correct output so the pipeline and analysis run end to end on CPU."""
    def __init__(self, path, dtype):
        self.identity = {"path": "stub", "dtype": dtype}

    def __call__(self, messages, max_new_tokens, chunk=None):  # chunk ignored
        user = messages[-1]["content"]
        opts = re.findall(r"^([A-F]): (.*)$", user, re.M)
        if not opts:
            words = re.findall(r"[A-Za-z]{6,}", user)
            text = "\n".join(words[-5:])
        else:
            l, t = opts[len(user) % len(opts)]
            text = f"The correct answer is {l}: {t}."
        return {"text": text, "tokens": 10, "prompt_tokens": len(user) // 4, "finite": True,
                "letter_probs": {l: 0.2 for l in "ABCDE"}}


def letter_of(it):
    return next(l for l, t in re.findall(r"^([A-F]): (.*)$", it["options"], re.M) if t == it["correct"])


def generate(engine, jobs, path, model_tag):
    """jobs: [(key, messages, max_new_tokens)]; appends to path, skipping keys already there."""
    done = {}
    if path.exists():
        done = {r["key"]: r for r in map(json.loads, path.read_text().splitlines())}
    todo = [j for j in jobs if j[0] not in done]
    print(f"[{model_tag}] {len(jobs)} generations, {len(todo)} to do -> {path.name}", flush=True)
    t0 = time.time()
    with path.open("a") as f:
        for n, (key, msgs, k) in enumerate(todo, 1):
            r = {"key": key, "model": model_tag, **engine(msgs, k)}
            f.write(json.dumps(r) + "\n"); f.flush(); done[key] = r
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {(time.time() - t0) / n:.1f}s each", flush=True)
    return done


def mean_ci(rows):
    """rows: [{'patient_id', 'loss'}] (loss = paired difference); patient-cluster bootstrap of the mean."""
    fit = M.cluster_bootstrap_ols(rows, lambda z: [1.0], 0, resamples=RESAMPLES, seed=SEED)
    return [fit["estimate"], fit["ci_low"], fit["ci_high"]]


def free():
    """Release GPU memory; callers must drop their own reference to the engine first."""
    try:
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()
    except ImportError:
        pass


def fp16check(items, out, Engine):
    rng = random.Random(SEED)
    sample = rng.sample(items, 130)
    jobs = []
    for i, it in enumerate(sample):
        docs = L.bm25_cut(it["documents"], it["question"] + "\n" + it["options"], PRIMARY) if i < 100 else it["documents"]
        jobs.append((f"{it['id']}|{'cut' if i < 100 else 'whole'}", L.qa_messages(docs, it), ANSWER_TOKENS))
    res, verdict = {}, {}
    for name, path in (("Qwen3.5-4B", LOCAL), ("Qwen3.5-9B", CLOUD)):
        for dtype in ("float16", "float32"):
            eng = Engine(path, dtype); print(json.dumps(eng.identity), flush=True)
            if dtype == "float16":  # self-check: chunked prefill must give the same greedy answer as one-shot prefill
                same = sum(eng(m, t)["text"] == eng(m, t, chunk=0)["text"] for _, m, t in jobs[:5])
                print(f"CHUNKCHECK {name}: {same}/5 identical answers with and without chunked prefill", flush=True)
            res[(name, dtype)] = generate(eng, jobs, out / f"fp16check-{name}-{dtype}.jsonl", f"{name}/{dtype}")
            del eng; free()
        a, b = res[(name, "float16")], res[(name, "float32")]
        both = [((k, m, t), it) for (k, m, t), it in zip(jobs, sample) if not a[k].get("oom") and not b[k].get("oom")]
        flips = sum(L.choice(a[k]["text"]) != L.choice(b[k]["text"]) for (k, _, _), _ in both)
        bad = sum((not a[k]["finite"]) or not a[k]["text"] for (k, _, _), _ in both)
        acc = {d: sum(L.choice(res[(name, d)][k]["text"]) == letter_of(it) for (k, _, _), it in both) / len(both)
               for d in ("float16", "float32")}
        verdict[name] = {"compared": len(both), "oom": {d: sum(bool(res[(name, d)][k].get("oom")) for k, _, _ in jobs)
                                                         for d in ("float16", "float32")},
                         "letter_flips": flips, "bad_fp16_outputs": bad, "accuracy": acc,
                         "use": "float16" if flips <= FP16_MAX_FLIPS and bad == 0 and len(both) >= 100 else "float32"}
    print("FP16CHECK " + json.dumps(verdict), flush=True)
    (out / "fp16check-summary.json").write_text(json.dumps(verdict, indent=1))


def main_study(items, out, Engine):
    local = Engine(LOCAL, os.environ.get("DTYPE_LOCAL", "float16")); print(json.dumps(local.identity), flush=True)
    drafts = generate(local, [(it["id"], [{"role": "system", "content": DRAFT_SYSTEM},
                                          {"role": "user", "content": f"Patient documents:\n{it['documents']}\n\nQuestion: {it['question']}"}],
                               DRAFT_TOKENS) for it in items], out / "drafts.jsonl", "local/draft")
    lwhole = generate(local, [(it["id"], L.qa_messages(it["documents"], it), ANSWER_TOKENS) for it in items],
                      out / "local-whole.jsonl", "local/whole")
    del local; free()

    payload = {}
    for it in items:
        payload[(it["id"], "C-whole")] = it["documents"]
        for s in SHARES:
            for code, q in (("q", it["question"]), ("draft", it["question"] + "\n" + drafts[it["id"]]["text"]),
                            ("opts", it["question"] + "\n" + it["options"])):
                payload[(it["id"], f"C-{code}@{s:g}")] = L.bm25_cut(it["documents"], q, s)
    cloud = Engine(CLOUD, os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    byid = {it["id"]: it for it in items}
    cans = generate(cloud, [(f"{i}|{c}", L.qa_messages(p, byid[i]), ANSWER_TOKENS) for (i, c), p in payload.items()],
                    out / "cloud.jsonl", "cloud")
    del cloud; free()

    conds = ["L-whole", "C-whole"] + [f"C-{c}@{s:g}" for s in SHARES for c in ("q", "draft", "opts")]
    rows = {c: [] for c in conds}
    for it in items:
        for c in conds:
            r = lwhole[it["id"]] if c == "L-whole" else cans[f"{it['id']}|{c}"]
            sent = "" if c == "L-whole" else payload[(it["id"], c)]
            rows[c].append({"patient_id": it["patient_id"], "oom": float(bool(r.get("oom"))),
                            "letter": float(L.choice(r["text"]) == letter_of(it)),
                            "text": float(L.correct(r["text"], it)), "capped": r["tokens"] >= ANSWER_TOKENS,
                            "evidence": L.evidence_recall(it["evidence"], sent) if sent else 0.0,
                            "words_sent": L.disclosure(it["documents"], sent)[0] if sent else 0.0})
    summary = {"n": len(items), "conditions": {}}
    for c in conds:
        rs = rows[c]; ev = [r["evidence"] for r in rs if r["evidence"] is not None]
        summary["conditions"][c] = {k: sum(r[k] for r in rs) / len(rs) for k in ("letter", "text", "capped", "words_sent", "oom")}
        summary["conditions"][c]["evidence"] = sum(ev) / len(ev)
        summary["conditions"][c]["letter_ci"] = mean_ci([{"patient_id": r["patient_id"], "loss": r["letter"]} for r in rs])

    def diff(a, b):
        return mean_ci([{"patient_id": x["patient_id"], "loss": x["letter"] - y["letter"]} for x, y in zip(rows[a], rows[b])])
    p = f"{PRIMARY:g}"
    h1, h2 = diff(f"C-draft@{p}", f"C-q@{p}"), diff(f"C-draft@{p}", "C-whole")
    summary["H1_draft_minus_q"] = {"diff_ci": h1, "verdict": "BETTER" if h1[1] > 0 else "NOT SHOWN"}
    summary["H2_draft_minus_whole"] = {"diff_ci": h2, "verdict": "NON-INFERIOR" if h2[1] > H2_MARGIN else "NOT SHOWN"}
    for s in SHARES:
        g = summary["conditions"]
        span = g[f"C-opts@{s:g}"]["letter"] - g[f"C-q@{s:g}"]["letter"]
        summary[f"gap_closed@{s:g}"] = (g[f"C-draft@{s:g}"]["letter"] - g[f"C-q@{s:g}"]["letter"]) / span if span else None
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n| Condition | Letter acc [95% CI] | Text acc | Evidence recall | Words sent | Capped | OOM |\n|---|---|---:|---:|---:|---:|---:|")
    for c, v in summary["conditions"].items():
        print(f"| {c} | {v['letter']:.3f} [{v['letter_ci'][1]:.3f}, {v['letter_ci'][2]:.3f}] | {v['text']:.3f} | "
              f"{v['evidence']:.3f} | {v['words_sent']:.3f} | {v['capped']:.3f} | {v['oom']:.3f} |")
    print(f"\nH1 C-draft@{p} − C-q@{p}: {h1[0]:+.4f} [{h1[1]:+.4f}, {h1[2]:+.4f}] {summary['H1_draft_minus_q']['verdict']}")
    print(f"H2 C-draft@{p} − C-whole: {h2[0]:+.4f} [{h2[1]:+.4f}, {h2[2]:+.4f}] {summary['H2_draft_minus_whole']['verdict']}")
    print("Gap closed: " + ", ".join(f"{s:g} {summary[f'gap_closed@{s:g}']}" for s in SHARES))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fp16check", "main", "quotes", "context", "local2b", "sh", "conf", "sh6", "dshift", "contrast", "fresh2", "orders", "redact", "complaints", "frontier", "minimise", "review2", "strongmask", "e1e2", "llmmin", "llmext"])
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="dry runs only: use the first N items")
    a = ap.parse_args()
    if a.limit and not a.dry:
        raise SystemExit("--limit is for dry runs; the study uses all 400 items")
    if a.stage in ("frontier", "minimise", "review2", "strongmask", "e1e2", "llmmin", "llmext"):
        import sh_items, round14, round15, round16, round17, round18, round19, round20
        db = Path(os.environ.get("SH_DB", Path.home() / "datasets/synthetic-hospital/benchmark_v1.3.db"))
        assert L.C.sha256_file(db) == sh_items.DB_SHA256, f"{db} is not the pinned Synthetic Hospital v1.3 database"
        out = Path(os.environ.get("LH_OUT", ROOT / "out")) / (("dry-" if a.dry else "") + os.environ.get("ORX_COMMIT", "local")[:12])
        out.mkdir(parents=True, exist_ok=True)
        {"frontier": round14, "minimise": round15, "review2": round16, "strongmask": round17, "e1e2": round18, "llmmin": round19, "llmext": round20}[a.stage].run(db, out, Stub if a.dry else HF)
        raise SystemExit(0)
    if a.stage == "complaints":
        import sh_items, round13
        db = Path(os.environ.get("SH_DB", Path.home() / "datasets/synthetic-hospital/benchmark_v1.3.db"))
        assert L.C.sha256_file(db) == sh_items.DB_SHA256, f"{db} is not the pinned Synthetic Hospital v1.3 database"
        out = Path(os.environ.get("LH_OUT", ROOT / "out")) / (("dry-" if a.dry else "") + os.environ.get("ORX_COMMIT", "local")[:12])
        out.mkdir(parents=True, exist_ok=True)
        items = sh_items.complaints(db)
        round13.run(items[: a.limit] if a.limit else items, out, Stub if a.dry else HF)
        raise SystemExit(0)
    if a.stage == "redact":
        import sh_items, round12
        db = Path(os.environ.get("SH_DB", Path.home() / "datasets/synthetic-hospital/benchmark_v1.3.db"))
        assert L.C.sha256_file(db) == sh_items.DB_SHA256, f"{db} is not the pinned Synthetic Hospital v1.3 database"
        out = Path(os.environ.get("LH_OUT", ROOT / "out")) / (("dry-" if a.dry else "") + os.environ.get("ORX_COMMIT", "local")[:12])
        out.mkdir(parents=True, exist_ok=True)
        sets = round12.sets_for(db)
        if a.limit:
            sets = [(n, it[: a.limit], *rest) for n, it, *rest in sets]
        round12.run(sets, out, Stub if a.dry else HF)
        raise SystemExit(0)
    if a.stage in ("fresh2", "orders"):
        import sh_items, pipeline
        out = Path(os.environ.get("LH_OUT", ROOT / "out")) / (("dry-" if a.dry else "") + os.environ.get("ORX_COMMIT", "local")[:12])
        Eng = Stub if a.dry else HF
        if a.stage == "fresh2":  # Synthetic Hospital train-split patients not used in round 6, new seed
            db = Path(os.environ.get("SH_DB", Path.home() / "datasets/synthetic-hospital/benchmark_v1.3.db"))
            assert L.C.sha256_file(db) == sh_items.DB_SHA256, f"{db} is not the pinned Synthetic Hospital v1.3 database"
            used = {it["patient_id"] for it in sh_items.build(db, splits=("train",))[0]}
            items = sh_items.build(db, splits=("train",), seed=sh_items.SEED + 1, exclude=used)[0]
            assert len(items) == 400 and not ({it["patient_id"] for it in items} & used)
            pipeline.run(items[: a.limit] if a.limit else items, out, Eng)
        else:  # LongHealth documents in two further seeded orders (the frontier study's orders 1 and 2)
            bench = L.load_benchmark(DATA)
            for k in (1, 2):
                items = L.build_items(bench, ("T1",), L.SEED + k)
                pipeline.run(items[: a.limit] if a.limit else items, out / f"order{k}", Eng)
        raise SystemExit(0)
    if a.stage == "contrast":
        import sh_items, round8
        db = Path(os.environ.get("SH_DB", Path.home() / "datasets/synthetic-hospital/benchmark_v1.3.db"))
        assert L.C.sha256_file(db) == sh_items.DB_SHA256, f"{db} is not the pinned Synthetic Hospital v1.3 database"
        lh, sh = L.build_items(L.load_benchmark(DATA), tasks=("T1",)), sh_items.build(db, splits=("train",))[0]
        assert len(lh) == 400 and len(sh) == 400
        out = Path(os.environ.get("LH_OUT", ROOT / "out")) / (("dry-" if a.dry else "") + os.environ.get("ORX_COMMIT", "local")[:12])
        out.mkdir(parents=True, exist_ok=True)
        round8.run(lh, sh, out, Stub if a.dry else HF)
        raise SystemExit(0)
    if a.stage == "dshift":
        import sh_items, round7
        db = Path(os.environ.get("SH_DB", Path.home() / "datasets/synthetic-hospital/benchmark_v1.3.db"))
        assert L.C.sha256_file(db) == sh_items.DB_SHA256, f"{db} is not the pinned Synthetic Hospital v1.3 database"
        lh, sh = L.build_items(L.load_benchmark(DATA), tasks=("T1",)), sh_items.build(db)[0]
        assert len(lh) == 400 and len(sh) == 400
        lh, sh = (lh[: a.limit], sh[: a.limit]) if a.limit else (lh, sh)
        out = Path(os.environ.get("LH_OUT", ROOT / "out")) / (("dry-" if a.dry else "") + os.environ.get("ORX_COMMIT", "local")[:12])
        out.mkdir(parents=True, exist_ok=True)
        round7.run(lh, sh, out, Stub if a.dry else HF)
        raise SystemExit(0)
    if a.stage == "conf":
        import sh_items
        db = Path(os.environ.get("SH_DB", Path.home() / "datasets/synthetic-hospital/benchmark_v1.3.db"))
        assert L.C.sha256_file(db) == sh_items.DB_SHA256, f"{db} is not the pinned Synthetic Hospital v1.3 database"
        items = L.build_items(L.load_benchmark(DATA), tasks=("T1",)) + sh_items.build(db)[0]
        assert len(items) == 800, len(items)
        items = items[: a.limit] if a.limit else items
        out = Path(os.environ.get("LH_OUT", ROOT / "out")) / (("dry-" if a.dry else "") + os.environ.get("ORX_COMMIT", "local")[:12])
        out.mkdir(parents=True, exist_ok=True)
        eng = (Stub if a.dry else HF)(LOCAL, "float16"); print(json.dumps(eng.identity), flush=True)
        generate(eng, [(it["id"], L.qa_messages(it["documents"], it), ANSWER_TOKENS) for it in items], out / "conf.jsonl", "local/conf")
        raise SystemExit(0)
    if a.stage in ("sh", "sh6"):
        import sh_items
        db = Path(os.environ.get("SH_DB", Path.home() / "datasets/synthetic-hospital/benchmark_v1.3.db"))
        assert L.C.sha256_file(db) == sh_items.DB_SHA256, f"{db} is not the pinned Synthetic Hospital v1.3 database"
        items = sh_items.build(db, splits=("train",) if a.stage == "sh6" else ("public", "heldout"))[0]
    else:
        items = L.build_items(L.load_benchmark(DATA), tasks=("T1",))
    assert len(items) == 400, len(items)
    items = items[: a.limit] if a.limit else items
    out = Path(os.environ.get("LH_OUT", ROOT / "out")) / (("dry-" if a.dry else "") + os.environ.get("ORX_COMMIT", "local")[:12])
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"stage": a.stage, "out": str(out), "local": LOCAL, "cloud": CLOUD, "revisions": REVISIONS,
                      "dtype_local": os.environ.get("DTYPE_LOCAL", "float16"), "dtype_cloud": os.environ.get("DTYPE_CLOUD", "float16"),
                      "shares": SHARES, "answer_tokens": ANSWER_TOKENS, "draft_tokens": DRAFT_TOKENS}), flush=True)
    if a.stage == "local2b":
        import round3
        round3.run(items, out, Stub if a.dry else HF)
    elif a.stage == "sh":
        import round3
        round3.run(items, out, Stub if a.dry else HF, whole_from_main=False, shares=(0.05, 0.1, 0.2))
    elif a.stage == "sh6":
        import round3
        round3.run(items, out, Stub if a.dry else HF, whole_from_main=False, shares=(0.05, 0.1))
    elif a.stage in ("quotes", "context"):
        import round2
        round2.run(a.stage, items, out, Stub if a.dry else HF)
    else:
        (fp16check if a.stage == "fp16check" else main_study)(items, out, Stub if a.dry else HF)
