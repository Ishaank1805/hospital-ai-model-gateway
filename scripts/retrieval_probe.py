"""Discover accessible benchmark artifacts and pin upstream revisions in SLURM."""
import json
import os
import subprocess
import urllib.request
from pathlib import Path


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "hospital-retrieval-research/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run via SLURM")
    result = {"job_id": os.environ["SLURM_JOB_ID"], "repositories": {}, "models": {}, "datasets": {}}
    for repo in ("gzxiong/MedRAG", "BioASQ/Evaluation-Measures", "bioinformatics-ua/BioASQ14b"):
        try:
            info = get(f"https://api.github.com/repos/{repo}")
            branch = info["default_branch"]
            tree = get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
            result["repositories"][repo] = {"revision": tree["sha"], "truncated": tree["truncated"],
                "files": [{"path": item["path"], "bytes": item.get("size")} for item in tree["tree"]
                          if item["type"] == "blob" and (repo != "bioinformatics-ua/BioASQ14b" or
                             "data/" in item["path"] or item["path"].endswith("README.md"))]}
        except Exception as error:
            result["repositories"][repo] = {"error": str(error)}
    for repo in ("ncbi/MedCPT-Query-Encoder", "ncbi/MedCPT-Article-Encoder"):
        try:
            info = get(f"https://huggingface.co/api/models/{repo}?blobs=true")
            result["models"][repo] = {"revision": info["sha"], "files": info.get("siblings", [])}
        except Exception as error:
            result["models"][repo] = {"error": str(error)}
    for repo in ("rag-datasets/rag-mini-bioasq", "MedRAG/pubmed"):
        try:
            info = get(f"https://huggingface.co/api/datasets/{repo}")
            result["datasets"][repo] = {"revision": info["sha"], "files": info.get("siblings", [])}
        except Exception as error:
            result["datasets"][repo] = {"error": str(error)}
    result["environment"] = subprocess.run(["df", "-h", ".", "/tmp"], capture_output=True, text=True).stdout
    output = Path("reports/retrieval/resource_probe.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(output), "job_id": result["job_id"],
                      "repositories": {k: v.get("revision", v) for k, v in result["repositories"].items()}}, indent=2))


if __name__ == "__main__":
    main()
