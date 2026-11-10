"""Select original EMR sentences with CPU mentions and Ada GPU concept retrieval."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def cpu_worker(task_path, artifacts, output):
    from kg_selector.mention_grounding import AliasLexicon,ClinicalMentionExtractor
    task = json.loads(Path(task_path).read_text())
    model = ClinicalMentionExtractor(AliasLexicon.from_artifacts(artifacts))
    pair = {"note":model(task["note"],"note"),"query":model(task["question"],"query")}
    if task.get("record_sections") is not None:pair["note"]["record_sections"]=task["record_sections"]
    with Path(output).open("x") as f: json.dump(pair,f)


def link_pair(index,pair):
    from kg_selector.mention_selection import clinical_mention
    texts = sorted({m["link_text"] for d in pair.values() for m in d["mentions"] if clinical_mention(m)})
    found = index.search(index.encode(texts),3) if texts else []
    cache = {text:[{"cui":c,"score":score,"in_graph":index.graph.has_node(c)} for c,score in row]
             for text,row in zip(texts,found)}
    for d in pair.values():
        for m in d["mentions"]: m["candidate_cuis"] = cache.get(m["link_text"],[])


def prepare_pair(note,question,cpu_python,artifacts,record_sections=None):
    with tempfile.TemporaryDirectory(prefix="kg-mention-") as directory:
        task_path = Path(directory)/"task.json";pair_path = Path(directory)/"mentions.json"
        task_path.write_text(json.dumps({"note":note,"question":question,"record_sections":record_sections}))
        # Preserve the venv executable path: resolving its symlink selects the base interpreter.
        subprocess.run([str(cpu_python.absolute()),str(Path(__file__).resolve()),"_cpu",str(task_path),
                        str(artifacts.resolve()),str(pair_path)],cwd=ROOT,check=True)
        return json.loads(pair_path.read_text())


def selected_annotations(pair,spans):
    return [m for m in pair["note"]["mentions"] if any(a<=m["start"] and m["end"]<=b for a,b in spans)]


def main():
    from kg_selector.mention_selection import POLICIES,features,select
    from kg_selector.mention_grounding import sha256
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--note",type=Path)
    source.add_argument("--emr",type=Path)
    p.add_argument("--question",required=True)
    p.add_argument("--cpu-python",required=True,type=Path,help="Separate CPU environment from requirements-mentions.lock")
    p.add_argument("--artifacts",required=True,type=Path)
    p.add_argument("--policy",required=True,choices=tuple(POLICIES))
    p.add_argument("--output",required=True,type=Path)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    if not a.question.strip(): p.error("--question cannot be empty")
    if not a.cpu_python.is_file(): p.error("--cpu-python must name an existing Python executable")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this GPU CLI inside an allowed Ada SLURM allocation")
    subprocess.run(["bash",str(ROOT/"scripts/kg_require_2080.sh")],check=True)
    from kg_selector.runtime import ConceptIndex
    from kg_selector.__main__ import project_emr
    from transformers import AutoTokenizer
    pins = json.loads((ROOT/"kg_selector/models.json").read_text())
    expected = json.loads((ROOT/"kg_selector/artifacts.json").read_text())
    if any(sha256(a.artifacts/name)!=digest for name,digest in expected.items()):
        raise ValueError("unrecognized concept artifacts")
    note,records = (a.note.read_text(),None) if a.note else project_emr(a.emr,with_records=True)
    pair = prepare_pair(note,a.question,a.cpu_python,a.artifacts,records)
    index = ConceptIndex(a.artifacts,pins["sapbert"]["revision"])
    link_pair(index,pair)
    f = features(pair["note"],pair["query"],index.neighbors)
    tokenizer = AutoTokenizer.from_pretrained(pins["reader"]["model"],revision=pins["reader"]["revision"])
    count = lambda text:len(tokenizer.encode(text,add_special_tokens=False))
    result = select(note,a.question,f,count,a.policy)
    diagnostics = [{"span":span,"direct":f["direct"][i],"graph":f["graph"][i],"lexical":f["lexical"][i]}
                   for i,span in enumerate(f["spans"]) if any(a<=span[0] and span[1]<=b for a,b in result["spans"])]
    result.update({"original_tokens":count(note),"selected_features":diagnostics,
                   "selected_mentions":selected_annotations(pair,result["spans"]),
                   "model_pins":{"sapbert":pins["sapbert"],"tokenizer":pins["reader"]},
                   "extractor_identity":pair["note"]["extractor"],"source_unit":f["source_unit"],
                   "selected_records":[r for r in (records or []) if any(a<=r["start"] and r["end"]<=b for a,b in result["spans"])],
                   "query_concept_groups":f["query_concept_groups"],
                   "source":str(a.note or a.emr),"source_format":"note" if a.note else "projected_structured_emr",
                   "prediction_source_hashes":{name:sha256(ROOT/name) for name in
                                               ("kg_selector/mention_selection.py","kg_selector/mention_grounding.py","kg_selector/__main__.py",
                                                "kg_selector/selection.py","kg_selector/refinement.py","kg_selector/runtime.py",
                                                "kg_selector/models.json","kg_selector/artifacts.json","ported/legacy_54fa835/emr.py",
                                                "requirements-mentions.lock","requirements-kg.lock","scripts/kg_mention_cli.py")}})
    with a.output.open("x") as out:json.dump(result,out,indent=2)
    print(f"Selected {count(result['context'])}/{count(note)} tokens; output {a.output}")


if __name__ == "__main__":
    if len(sys.argv)==5 and sys.argv[1]=="_cpu":cpu_worker(*sys.argv[2:])
    else:main()
