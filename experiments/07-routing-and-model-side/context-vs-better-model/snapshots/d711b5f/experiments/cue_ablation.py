"""Audit whether clinical tie-break cues change the selected chart passage."""
import hashlib
import json
import urllib.request

import contrast_passages as contrast
from longhealth_headroom import DIGEST, URL


def main():
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Benchmark checksum mismatch")
    benchmark = json.loads(data)
    original_rank = contrast.rank_passage
    with_cues = {case["id"]: case for case in contrast.make_cases(benchmark)}
    contrast.rank_passage = lambda *args: original_rank(*args)[:3]
    without_cues = {case["id"]: case for case in contrast.make_cases(benchmark)}
    if with_cues.keys() != without_cues.keys():
        raise ValueError("Ablation changed the eligible cohort")
    changes = [key for key in with_cues if with_cues[key]["expanded"] != without_cues[key]["expanded"]]
    print(json.dumps({"items": len(with_cues), "changed_passage_count": len(changes),
                      "changed_ids": changes,
                      "comparison": "clinical tie-break cues versus option contrast alone"}), flush=True)


if __name__ == "__main__":
    main()
