"""Measure lightweight tool-selection baselines on MedCTA reference chains."""
import hashlib
import json
import re
import statistics
import os
import random
import subprocess
import sys
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

root = Path.home() / "tah"
if not Path.cwd().resolve().is_relative_to(root.resolve()):
    raise RuntimeError("Expected Ada project directory")
if "--worker" not in sys.argv:
    env = os.environ | {"HF_HOME": str(root / "hf"), "HF_HUB_OFFLINE": "1",
                        "XDG_CACHE_HOME": str(root / "cache"), "TMPDIR": str(root / "tmp")}
    subprocess.run([str(root / ".venv-crossed/bin/python"), "-B", __file__, "--worker"],
                   env=env, check=True)
    sys.exit(0)

directory = root / "datasets" / "medcta"
directory.mkdir(parents=True, exist_ok=True)
rows = []
for offset, count in ((0, 100), (100, 7)):
    path = directory / f"evidence-{offset}.json"
    if not path.exists():
        query = urllib.parse.urlencode({"dataset": "IVUL-KAUST/MedCTA", "config": "default",
                                       "split": "train", "offset": offset, "length": count})
        with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + query,
                                    timeout=45) as response:
            raw = response.read(4_000_001)
        if len(raw) > 4_000_000:
            raise ValueError("Unexpected response size")
        subset = [entry["row"] for entry in json.loads(raw)["rows"]]
        if len(subset) != count:
            raise ValueError("Incomplete data response")
        fields = ("id", "question", "modality", "trajectory", "gt_answer_json")
        path.write_text(json.dumps([{key: row[key] for key in fields} for row in subset]))
    raw = path.read_bytes()
    print(json.dumps({"offset": offset, "metadata_sha256": hashlib.sha256(raw).hexdigest()}), flush=True)
    rows.extend(json.loads(raw))
def extract(trajectory):
    sources = {"ocr": [], "vision": []}
    call_names = {}
    pending = []
    for event in json.loads(trajectory):
        for call in event.get("tool_calls") or ():
            name = call.get("function", {}).get("name") or call.get("name", "")
            pending.append(name)
            if call.get("id"):
                call_names[call["id"]] = name
        role = event.get("role")
        if role not in ("tool", "function", "environment"):
            continue
        name = event.get("name") or call_names.get(event.get("tool_call_id"))
        queued = pending.pop(0) if pending else ""
        name = (name or queued).lower()
        content = event.get("content")
        if not content:
            continue
        content = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if "ocr" in name:
            sources["ocr"].append(content)
        elif "description" in name:
            sources["vision"].append(content)
    return {key: " ".join(values)[:1500] for key, values in sources.items()}


def norm(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", value))


cohort = []
roles = Counter()
for row in rows:
    roles.update(event.get("role", "") for event in json.loads(row["trajectory"]))
    sources = extract(row["trajectory"])
    if all(sources.values()):
        checks = json.loads(row["gt_answer_json"])
        if checks.get("whitelist"):
            cohort.append((row, sources, checks))
print(json.dumps({"items": len(rows), "paired_evidence_items": len(cohort),
                  "trajectory_roles": roles, "modalities": Counter(row["modality"] for row, _, _ in cohort)}),
      flush=True)
if len(cohort) < 10:
    raise ValueError("Too few items with two attributed sources for an evidence comparison")

dependencies = root / "engine/runs/f3d2cab3-d968-44a7-ab2c-ca72331fe061/repo/ocr-deps"
if not (dependencies / "rapidocr_onnxruntime").is_dir():
    raise RuntimeError("Previously installed OCR dependency directory is unavailable")
arrow_dependencies = Path.cwd() / "parquet-deps"
subprocess.run([sys.executable, "-B", "-m", "pip", "--disable-pip-version-check", "install",
                "--no-cache-dir", "--no-deps", "--only-binary=:all:", "--target",
                str(arrow_dependencies), "pyarrow==18.1.0"], check=True)
sys.path[:0] = [str(dependencies), str(arrow_dependencies)]
import pyarrow.parquet as parquet
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
print(json.dumps({"ocr_engine": "rapidocr-onnxruntime 1.4.4"}), flush=True)
artifact = directory / "train-4c7cca4.parquet"
if not artifact.exists():
    url = "https://huggingface.co/datasets/IVUL-KAUST/MedCTA/resolve/4c7cca4/data/train.parquet"
    with urllib.request.urlopen(url, timeout=90) as response:
        raw = response.read(32_000_001)
    if len(raw) > 32_000_000 or not raw.startswith(b"PAR1") or not raw.endswith(b"PAR1"):
        raise ValueError("Unexpected MedCTA parquet payload")
    temp = artifact.with_suffix(".partial")
    temp.write_bytes(raw)
    temp.replace(artifact)
print(json.dumps({"parquet_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}), flush=True)
table = parquet.read_table(artifact, columns=["id", "image"])
assets = {str(row["id"]): row["image"]["bytes"] for row in table.to_pylist()}
cohort = random.Random(625).sample(cohort, min(32, len(cohort)))
print(json.dumps({"live_ocr_items": [row["id"] for row, _, _ in cohort]}), flush=True)

def live_ocr(item_id):
    data = assets[str(item_id)]
    if not data or len(data) > 6_000_000:
        raise ValueError("Missing image bytes or image exceeds trial byte limit")
    result, _ = ocr(data)
    return " ".join(entry[1] for entry in (result or []))[:1500]


import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    name, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")
results = []
with torch.inference_mode(), Path("evidence-replay.jsonl").open("w") as out:
    for index, (row, sources, checks) in enumerate(cohort):
        live = live_ocr(row["id"])
        arms = {"vision": {"vision": sources["vision"]},
                "reference_fusion": sources,
                "live_ocr": {"ocr": live},
                "live_fusion": {"vision": sources["vision"], "ocr": live}}
        scores = {}
        for arm, evidence in arms.items():
            prompt = "Answer the question concisely. Use the observations when relevant.\n"
            prompt += "\n".join(f"{key}: {value}" for key, value in evidence.items())
            prompt += "\nQuestion: " + row["question"]
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to("cuda")
            result = model.generate(**inputs, max_new_tokens=48, do_sample=False,
                                    pad_token_id=tok.eos_token_id, temperature=None, top_p=None, top_k=None)
            answer = " " + norm(tok.decode(result[0, inputs.input_ids.shape[1]:],
                                            skip_special_tokens=True)) + " "
            def contains(phrase):
                tokenized = norm(str(phrase))
                return bool(tokenized and f" {tokenized} " in answer)
            scores[arm] = all(any(contains(phrase) for phrase in
                                  (group if isinstance(group, list) else [group]))
                              for group in checks["whitelist"])
        results.append(scores)
        out.write(json.dumps({"id": row["id"], "scores": scores, "live_ocr_characters": len(live)}) + "\n")
        if (index + 1) % 10 == 0:
            print(json.dumps({"evaluated": index + 1}), flush=True)
for arm in results[0]:
    print(json.dumps({"arm": arm, "reference_phrase_coverage": statistics.mean(r[arm] for r in results)}),
          flush=True)
for baseline in ("vision", "reference_fusion", "live_ocr"):
    delta = [int(row["live_fusion"]) - int(row[baseline]) for row in results]
    rng = random.Random(762)
    samples = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(4000))
    print(json.dumps({"comparison": "live_fusion_vs_" + baseline, "gain": statistics.mean(delta),
                      "rescues": delta.count(1), "regressions": delta.count(-1),
                      "paired_95ci": [samples[100], samples[3899]]}), flush=True)
