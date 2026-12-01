"""GPU resources, loaded only by the CLI/evaluation stages that need them."""
from __future__ import annotations

import gc
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np

from .selection import category_indices, graph_weights, lexical_scores, rank_scores
from .mention_grounding import sha256

ROOT = Path(__file__).resolve().parents[1]
SAPBERT = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
CATEGORIES = {"diagnosis", "symptom", "comorbidity", "lab", "vitals", "medicine", "history",
              "comment", "recommended_labs", "demographics", "discharge"}
RELATIONS = {"cause of", "due to", "causative agent of", "has causative agent",
             "has associated finding", "associated finding of", "has definitional manifestation",
             "definitional manifestation of", "has finding site", "finding site of",
             "has pathological process", "pathological process of", "has associated morphology",
             "associated morphology of", "has clinical course", "clinical course of",
             "occurs after", "occurs before"}
EXTRACTION = '''Extract explicitly mentioned clinical search terms and explicitly requested record categories from the question. Return ONLY JSON:
{"categories": [], "terms": []}
Categories allowed: diagnosis, symptom, comorbidity, lab, vitals, medicine, history, comment, recommended_labs, demographics, discharge.
Use categories only for requests for a record section, e.g. "show medications". Retain the specific clinical terms as well, e.g. "diabetes medications" returns categories ["medicine"] and terms ["diabetes"].
Keep drugs, abbreviations, anatomical sites, laterality, dates and clinical qualifiers. Normalize colloquial words without inventing a diagnosis. "leg pain when walking" stays "leg pain when walking", NOT "peripheral artery disease".
Negated conditions may be search targets: "was pneumonia ruled out?" must retain "pneumonia". Never turn negation or speculation into a confirmed finding. These are search terms, not patient facts.
Do not answer the question. Do not include generic instruction words as clinical terms.
General section names such as "medications", "diagnosis", "symptoms", "labs", and "history" belong ONLY in categories, never in terms.
Examples:
"Show my medications" -> {"categories":["medicine"],"terms":[]}
"Was pneumonia ruled out?" -> {"categories":[],"terms":["pneumonia"]}
"Why was metformin stopped?" -> {"categories":[],"terms":["metformin"]}
"I have left leg pain" -> {"categories":[],"terms":["left leg pain"]}
"No fever but cough" -> {"categories":[],"terms":["cough"]}
"Hello" -> {"categories":[],"terms":[]}
Question: '''


def load_source(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    mod = importlib.util.module_from_spec(spec)
    # dataclasses resolves annotations through sys.modules.
    import sys
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_extraction(text, question):
    """Strict types at the model boundary. Malformed JSON falls back to the query."""
    text = text.strip()
    if text.startswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    try:
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError("expected object")
        cats, terms = obj.get("categories", []), obj.get("terms", [])
        if not isinstance(cats, list) or not isinstance(terms, list):
            raise ValueError("expected arrays")
        cats = list(dict.fromkeys(c.strip() for c in cats if isinstance(c, str) and c.strip() in CATEGORIES))
        terms = list(dict.fromkeys(t.strip() for t in terms if isinstance(t, str) and t.strip()))[:12]
        return {"categories": cats, "terms": terms, "parse_error": False}
    except (ValueError, TypeError):
        return {"categories": [], "terms": [question], "parse_error": True}


def check_gpu():
    import os
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU stages must run in a SLURM allocation")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU stage requires an Ada SLURM GPU allocation")
    if not torch.cuda.get_device_name().endswith("RTX 2080 Ti"):
        raise RuntimeError("GPU stages require an RTX 2080 Ti")
    return torch


class Generator:
    def __init__(self, model_id, revision):
        self.torch = check_gpu()
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=self.torch.float16,
                                           attn_implementation="sdpa").to("cuda").eval()
        self.identity = {"model": model_id, "revision": revision, "torch": self.torch.__version__,
                         "transformers": transformers.__version__, "gpu": self.torch.cuda.get_device_name(),
                         "dtype": "float16", "attention": "sdpa", "do_sample": False,
                         "model_class": type(self.model).__name__}

    def generate(self, messages, max_new_tokens=192, batch_size=8):
        from transformers import LogitsProcessor, LogitsProcessorList
        torch = self.torch

        class FiniteLogits(LogitsProcessor):
            def __call__(self, input_ids, scores):
                if torch.isnan(scores).any() or torch.isposinf(scores).any():
                    raise FloatingPointError("non-finite generation logits; this run is invalid")
                return scores

        results = []
        for start in range(0, len(messages), batch_size):
            batch = messages[start:start + batch_size]
            texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False) for m in batch]
            enc = self.tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            if enc.input_ids.shape[1] > 4096:
                raise ValueError("input exceeds the declared 4096-token limit; no silent truncation")
            with self.torch.inference_mode():
                out = self.model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                          pad_token_id=self.tok.pad_token_id,
                                          logits_processor=LogitsProcessorList([FiniteLogits()]))
            for row in out[:, enc.input_ids.shape[1]:]:
                results.append(self.tok.decode(row, skip_special_tokens=True).strip())
        return results

    def close(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


def extract_queries(generator, questions, original=False, batch_size=8):
    if original:
        import ast
        tree = ast.parse((ROOT / "ported/legacy_54fa835/term_extractor.py").read_text())
        constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id in ("_CATEGORIES_PROMPT", "_TERMS_PROMPT")}
        prompts = [constants["_CATEGORIES_PROMPT"], constants["_TERMS_PROMPT"]]
        outputs = []
        for prompt in prompts:
            outputs.append(generator.generate([[{"role": "user", "content": prompt.format(query=q)}]
                                               for q in questions], max_new_tokens=80, batch_size=batch_size))
        result = []
        for q, a, b in zip(questions, *outputs):
            def part(t, key):
                if t.strip().startswith("```"):
                    t = "\n".join(t.strip().splitlines()[1:-1])
                try:
                    return json.loads(t).get(key, [])
                except (ValueError, AttributeError):
                    return None
            parsed = parse_extraction(json.dumps({"categories": part(a, "categories"), "terms": part(b, "terms")}), q)
            if not parsed["categories"] and not parsed["terms"]:
                parsed["terms"] = [q]  # Reproduce legacy's valid-empty fallback in the adapted control only.
            result.append({**parsed, "raw": [a, b]})
        return result
    texts = generator.generate([[{"role": "user", "content": EXTRACTION + q}] for q in questions],
                               max_new_tokens=192, batch_size=batch_size)
    results = []
    generic = {"medication", "medications", "medicine", "medicines", "diagnosis", "diagnoses",
               "symptom", "symptoms", "lab", "labs", "lab results", "history", "medical history", "vitals"}
    for q, text in zip(questions, texts):
        parsed = parse_extraction(text, q)
        parsed["terms"] = [t for t in parsed["terms"] if t.lower() not in generic]
        results.append({**parsed, "raw": text})
    return results


class ConceptIndex:
    """Batch SapBERT encoding and FAISS search; no query-time model reloads."""
    def __init__(self, artifact_dir, revision):
        path = Path(artifact_dir)
        expected = json.loads((ROOT / "kg_selector/artifacts.json").read_text())
        for name in ("GraphModel_SNOMED_CUI_Embedding.pkl", "SNOMED_CUI_MAJID_Graph_wSelf.pkl"):
            if sha256(path / name) != expected[name]:
                raise ValueError(f"unrecognized concept artifact: {name}")
        import faiss
        from transformers import AutoModel, AutoTokenizer
        self.torch = check_gpu()
        # Only load the trusted, user-supplied project artifacts.
        with (path / "GraphModel_SNOMED_CUI_Embedding.pkl").open("rb") as f:
            raw = pickle.load(f)
        self.cuis = list(raw)
        matrix = np.stack([np.asarray(raw[k]).squeeze() for k in self.cuis]).astype("float32")
        del raw
        faiss.normalize_L2(matrix)
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)
        del matrix
        with (path / "SNOMED_CUI_MAJID_Graph_wSelf.pkl").open("rb") as f:
            self.graph = pickle.load(f)
        self.tok = AutoTokenizer.from_pretrained(SAPBERT, revision=revision)
        self.model = AutoModel.from_pretrained(SAPBERT, revision=revision).to("cuda").eval()

    def encode(self, texts, batch_size=64, pooling="pooler"):
        arrays = []
        for start in range(0, len(texts), batch_size):
            enc = self.tok([t.lower().strip() for t in texts[start:start+batch_size]],
                           truncation=True, max_length=256, padding=True, return_tensors="pt").to("cuda")
            with self.torch.inference_mode():
                out = self.model(**enc)
                v = (out.last_hidden_state[:, 0, :] if pooling == "cls" else out.pooler_output).float()
                v = self.torch.nn.functional.normalize(v, dim=1)
                if not self.torch.isfinite(v).all():
                    raise FloatingPointError("non-finite SapBERT features")
            arrays.append(v.cpu().numpy())
        return np.concatenate(arrays) if arrays else np.empty((0, 768), dtype="float32")

    def search(self, vectors, k=20):
        scores, indices = self.index.search(vectors.astype("float32"), k)
        return [[(self.cuis[i], float(s)) for i, s in zip(idx, row) if i >= 0]
                for idx, row in zip(indices, scores)]

    def neighbors(self, cui):
        if cui not in self.graph:
            return []
        return [n for n in self.graph.neighbors(cui) if n != cui
                and self.graph.get_edge_data(cui, n).get("label", "") in RELATIONS]

    def score_note(self, note, spans, question, extracted):
        """Return auditable sentence features, including an adapted legacy baseline."""
        texts = [note[s:e] for s, e in spans]
        if not texts:
            return {"spans": [], "scores": [], "no_graph_scores": [], "original_kept": [], "seeds": []}
        terms = extracted["terms"] or [question]
        qvec = self.encode(terms)
        seeds = {}
        for row in (self.search(qvec, 10) if extracted["terms"] else []):
            for cui, score in row:
                if score >= .7:
                    seeds[cui] = max(score, seeds.get(cui, 0))
        weighted = graph_weights(seeds, self.neighbors)
        # Literal legacy expansion has no fan-out cap or hop discount.
        old_set, frontier = set(seeds), set(seeds)
        for _ in range(2):
            nxt = {n for c in frontier for n in self.neighbors(c)} - old_set
            old_set |= nxt
            frontier = nxt
        svec = self.encode(texts)
        candidates = self.search(svec)
        original = [i for i, row in enumerate(candidates) if any(c in old_set and s >= .5 for c, s in row)]
        categories = category_indices(note, spans, extracted["categories"])
        original = sorted(set(original) | set(categories))
        graph = [max((weighted.get(c, 0) * s for c, s in row if s >= .5), default=0.) for row in candidates]
        direct = (svec @ qvec.T).max(axis=1).tolist()
        lexical = lexical_scores(texts, question + " " + " ".join(terms))
        for i in categories:
            lexical[i] = 1.0
        return {"spans": [list(s) for s in spans], "scores": rank_scores(direct, lexical, graph),
                "no_graph_scores": rank_scores(direct, lexical, graph, False), "original_kept": original,
                "direct": direct, "lexical": lexical, "graph": graph,
                "required": categories if not extracted["terms"] else [],
                "seeds": list(seeds), "expanded": len(weighted), "original_expanded": len(old_set)}
