"""Download pinned public assets locally; no clinical text leaves the machine."""
import argparse
import json
from pathlib import Path
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-pilot", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    laya = snapshot_download("convaiinnovations/laya", revision="7b928d828b7b0e022f929d9bd2e44165aa270148",
                             allow_patterns=["rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*"])
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", revision="aa8e72537993ba99e69dfaafa59ed015b17504d1").save_pretrained(".cache/qa_tokenizer")
    paths = {"laya": laya, "tokenizer": str(Path(".cache/qa_tokenizer").resolve())}
    if args.qa_pilot:
        paths["qa_pilot"] = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775",
                                             allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])
    Path(".cache/models.json").write_text(json.dumps(paths, indent=2) + "\n")
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
