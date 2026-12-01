"""Independent oracle-span name-to-CUI sanity check; not clinical NER accuracy."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kg_selector.mention_grounding import sha256

REVISION="14578232bb6cdf290fea9dd7fee60a3e01ee6fd5"
BASE=f"https://raw.githubusercontent.com/chanzuckerberg/MedMentions/{REVISION}/full/data/"


def parse(path,test_ids):
    result=[]
    with gzip.open(path,"rt") as f:
        for block in f.read().strip().split("\n\n"):
            lines=block.splitlines()
            if not lines or lines[0].split("|",1)[0] not in test_ids:continue
            title=lines[0].split("|",2)[2];abstract=lines[1].split("|",2)[2];text=title+" "+abstract
            for line in lines[2:]:
                pid,start,end,surface,types,cui=line.split("\t")
                start,end=int(start),int(end)
                if text[start:end]!=surface:raise ValueError("PubTator offsets differ from source")
                cuis=sorted(set(re.findall(r"C\d{7,}",cui)))
                if cuis:result.append({"document_id":pid,"start":start,"end":end,"text":surface,"semantic_types":types.split(","),"gold_cuis":cuis})
    return result


def prepare(a):
    a.cache.mkdir(parents=True,exist_ok=True)
    names=("corpus_pubtator.txt.gz","corpus_pubtator_pmids_test.txt")
    for name in names:
        path=a.cache/name
        if not path.exists():urllib.request.urlretrieve(BASE+name,path)
    ids=set((a.cache/names[1]).read_text().split())
    rows=parse(a.cache/names[0],ids)
    key=lambda r:hashlib.sha256(f"oracle-name-v1:{r['document_id']}:{r['start']}:{r['end']}".encode()).hexdigest()
    sample=sorted(rows,key=key)[:1000]
    if len(sample)!=1000:raise ValueError("not enough test mentions")
    output=ROOT/"data/medmentions_test_oracle1000.jsonl"
    with output.open("x") as f:
        for r in sample:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    with (ROOT/"data/medmentions_test_oracle1000.lock.json").open("x") as f:
        json.dump({"repository":"chanzuckerberg/MedMentions","revision":REVISION,"split":"official test",
                   "source_hashes":{name:sha256(a.cache/name) for name in names},"sample_sha256":sha256(output),
                   "test_documents":len(ids),"test_annotated_mentions":len(rows),"sample_mentions":1000,
                   "selection":"First1000 by SHA256(oracle-name-v1:document_id:start:end); no vocabulary/gold-CUI-based filtering",
                   "scope":"Gold oracle mention names in biomedical abstracts, not EMR mention detection or contextual disambiguation"},f,indent=2)


def evaluate(a):
    from kg_selector.runtime import ConceptIndex
    path=ROOT/"data/medmentions_test_oracle1000.jsonl"
    lock=json.loads((ROOT/"data/medmentions_test_oracle1000.lock.json").read_text())
    if sha256(path)!=lock["sample_sha256"]:raise ValueError("oracle sample changed")
    expected=json.loads((ROOT/"kg_selector/artifacts.json").read_text())
    if any(sha256(a.artifacts/name)!=digest for name,digest in expected.items()):raise ValueError("index artifact changed")
    pins=json.loads((ROOT/"kg_selector/models.json").read_text())["sapbert"]
    index=ConceptIndex(a.artifacts,pins["revision"])
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    texts=sorted({r["text"] for r in rows});raw=index.search(index.encode(texts),5)
    cache=dict(zip(texts,raw));universe=set(index.cuis)
    for r in rows:
        r["covered_in_supplied_index"]=bool(set(r["gold_cuis"])&universe)
        r["candidates"]=[{"cui":c,"score":score} for c,score in cache[r["text"]]]
    covered=[r for r in rows if r["covered_in_supplied_index"]]
    def stats(part):
        return {"n":len(part),**{f"recall_at{k}":sum(bool(set(r["gold_cuis"])&{c["cui"] for c in r["candidates"][:k]}) for r in part)/max(1,len(part)) for k in (1,3,5)}}
    a.run.mkdir(parents=True,exist_ok=False)
    with (a.run/"predictions.jsonl").open("x") as f:
        for r in rows:f.write(json.dumps(r)+"\n")
    report={"all_sampled_mentions":stats(rows),"index_covered_mentions":stats(covered),"unique_surface_strings":len(texts),
            "model":pins,"pooling":"supplied-index-compatible pooler","gpu":index.torch.cuda.get_device_name(),
            "data":lock,"scope":"Oracle mention names only; independent annotations, biomedical abstracts not EMRs; no NER or contextual linker claim",
            "use_in_compaction":"Diagnostic only; no QA policy/threshold tuning from this sample"}
    with (a.run/"summary.json").open("x") as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","evaluate"))
    p.add_argument("--cache",type=Path)
    p.add_argument("--run",type=Path)
    p.add_argument("--artifacts",type=Path)
    a=p.parse_args()
    if a.stage=="prepare" and a.cache is None:p.error("prepare needs --cache")
    if a.stage=="evaluate" and (a.run is None or a.artifacts is None):p.error("evaluate needs --run and --artifacts")
    globals()[a.stage](a)


if __name__=="__main__":main()
