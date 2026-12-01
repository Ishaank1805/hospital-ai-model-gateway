"""
Stage B: LLM Evidence Annotation Module using Google Gemini API (Free Tier).
Supports Google Gemini native endpoint (e.g. gemini-3.5-flash-lite, gemini-3.1-flash-lite)
with strict JSON mode, 500 RPD, and 15 RPM rate limiting.
"""

import os
import re
import json
import time
import requests
from pathlib import Path
from typing import Dict, Any, List, Optional

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.1-flash-lite"

ANNOTATION_PROMPT_TEMPLATE = """You are an expert clinical evidence annotator for clinical NLP systems.
Your objective is to identify the MINIMUM SUFFICIENT verbatim quotes from the clinical note that directly and factually substantiate the given answer to a clinical question or directive.

CLINICAL NOTE:
\"\"\"
{note}
\"\"\"

QUESTION: {question}
ANSWER: {answer}
TASK CATEGORY: {task}

CRITICAL ANNOTATION RULES:
1. 'evidence_quotes': Array of strings. Every quote MUST be an EXACT VERBATIM SUBSTRING of the clinical note.
   Do not paraphrase, truncate mid-word, or alter punctuation. Copy directly from the note.
2. Select only the MINIMUM necessary sentences/clauses needed to substantiate the answer. Do not include unrelated surrounding sentences.
3. 'support_level': Classify the evidentiary support as:
   - "full": The quotes completely and unambiguously prove the entire answer.
   - "partial": The quotes substantiate part of the answer, but key facts are missing or inferred.
   - "unsupported": The note does not contain facts to substantiate the answer.
   - "conflicting": The note directly contradicts or conflicts with the answer.
4. 'critical_facts': Structured dictionary identifying:
   - "diagnoses": list of string objects/terms
   - "treatments": list of treatments, medications, procedures
   - "temporal_markers": list of dates, durations, timing
   - "negation": list of negated findings
5. 'abstain': Boolean (true if answer is ungrounded, contradictory, or unsupported by note; false if grounded).
6. 'rationale': Brief explanation (1-2 sentences) of clinical grounding.

Respond strictly in valid JSON matching this schema:
{{
  "evidence_quotes": ["quote 1", "quote 2"],
  "support_level": "full",
  "critical_facts": {{
    "diagnoses": [],
    "treatments": [],
    "temporal_markers": [],
    "negation": []
  }},
  "abstain": false,
  "rationale": "Clinical rationale"
}}
"""


class GeminiEvidenceAnnotator:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        cache_file: Optional[str] = "data/gemini_evidence_cache.jsonl",
        max_tokens: int = 500,
        temperature: float = 0.0,
        request_interval_s: float = 4.2  # 15 RPM = ~4.0s per request
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            env_path = Path(__file__).resolve().parent.parent / ".env"
            if env_path.exists():
                with open(env_path) as f:
                    for line in f:
                        if "GEMINI_API_KEY" in line:
                            parts = line.strip().split("=", 1)
                            if len(parts) == 2:
                                self.api_key = parts[1].strip("\"' ")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY must be set in environment or .env file.")

        self.model = model.replace("models/", "")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.request_interval_s = request_interval_s
        self.last_request_time = 0.0

        self.cache_file = Path(cache_file) if cache_file else None
        self.cache: Dict[str, Dict[str, Any]] = {}
        self._load_cache()

    def _get_cache_key(self, patient_id: str, task: str, question: str) -> str:
        return f"{patient_id}::{task}::{question}"

    def _load_cache(self):
        if self.cache_file and self.cache_file.exists():
            with open(self.cache_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            record = json.loads(line)
                            k = record.get("_cache_key") or self._get_cache_key(
                                record.get("patient_id", ""),
                                record.get("task", ""),
                                record.get("question", "")
                            )
                            if record.get("status") == "success":
                                self.cache[k] = record
                        except Exception:
                            continue

    def _save_cache_record(self, record: Dict[str, Any]):
        if self.cache_file and record.get("status") == "success":
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _rate_limit_wait(self):
        """Enforces rate limiting to adhere to 15 RPM free tier."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.request_interval_s:
            time.sleep(self.request_interval_s - elapsed)
        self.last_request_time = time.time()

    def annotate_example(
        self,
        note: str,
        question: str,
        answer: str,
        task: str,
        patient_id: str = "anon",
        retries: int = 3
    ) -> Dict[str, Any]:
        """
        Queries Google Gemini API for structured clinical evidence quotes and metadata.
        """
        cache_key = self._get_cache_key(patient_id, task, question)
        if cache_key in self.cache:
            return self.cache[cache_key]

        prompt_text = ANNOTATION_PROMPT_TEMPLATE.format(
            note=note,
            question=question,
            answer=answer,
            task=task
        )

        payload = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
                "responseMimeType": "application/json"
            }
        }

        result = {
            "_cache_key": cache_key,
            "patient_id": patient_id,
            "task": task,
            "question": question,
            "evidence_quotes": [],
            "support_level": "unsupported",
            "critical_facts": {},
            "abstain": True,
            "rationale": "",
            "raw_response": "",
            "status": "error"
        }

        active_models = [self.model, FALLBACK_MODEL]

        for attempt in range(retries):
            model_to_use = active_models[attempt % len(active_models)]
            url = f"{GEMINI_API_URL.format(model=model_to_use)}?key={self.api_key}"

            self._rate_limit_wait()
            t0 = time.time()
            try:
                resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=30)
                dur = round(time.time() - t0, 2)

                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates and "content" in candidates[0]:
                        parts = candidates[0]["content"].get("parts", [])
                        raw_text = parts[0].get("text", "").strip() if parts else ""
                        result["raw_response"] = raw_text
                        result["latency_s"] = dur
                        result["model_used"] = model_to_use

                        # Clean and parse JSON
                        clean_json = raw_text
                        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean_json)
                        if match:
                            clean_json = match.group(1).strip()
                        else:
                            s_idx = clean_json.find("{")
                            e_idx = clean_json.rfind("}")
                            if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
                                clean_json = clean_json[s_idx:e_idx+1]

                        try:
                            parsed = json.loads(clean_json)
                            result["evidence_quotes"] = parsed.get("evidence_quotes", [])
                            result["support_level"] = str(parsed.get("support_level", "full")).lower()
                            result["critical_facts"] = parsed.get("critical_facts", {})
                            result["abstain"] = bool(parsed.get("abstain", False))
                            result["rationale"] = parsed.get("rationale", "")
                            result["status"] = "success"
                            break
                        except json.JSONDecodeError as jde:
                            result["parse_error"] = str(jde)
                            result["status"] = "parse_error"

                elif resp.status_code == 429:
                    # Rate limit hit: sleep with backoff
                    wait_time = (2 ** (attempt + 1)) * 3
                    time.sleep(wait_time)
                else:
                    result["http_error"] = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    time.sleep(2)
            except Exception as e:
                result["error"] = str(e)
                time.sleep(2)

        if result["status"] == "success":
            self.cache[cache_key] = result
            self._save_cache_record(result)

        return result

    def batch_annotate(
        self,
        records: List[Dict[str, Any]],
        max_workers: int = 1,
        progress_callback: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Annotates clinical records sequentially adhering to 15 RPM free tier quota.
        """
        results = []
        for idx, rec in enumerate(records):
            res = self.annotate_example(
                note=rec["note"],
                question=rec["question"],
                answer=rec["answer"],
                task=rec.get("task", "Question Answering"),
                patient_id=str(rec.get("patient_id", f"idx_{idx}"))
            )
            results.append(res)
            if progress_callback:
                progress_callback(idx + 1, len(records), res)

        return results
