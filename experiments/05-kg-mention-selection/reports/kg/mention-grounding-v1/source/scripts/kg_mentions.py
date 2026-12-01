"""Separate mention prototype: CPU extraction, then candidate linking on Ada."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def read(path):
    with Path(path).open() as f:return [json.loads(line) for line in f if line.strip()]


def write(path,rows):
    with Path(path).open("x") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")


def extract(a):
    from kg_selector.mention_grounding import AliasLexicon,ClinicalMentionExtractor
    lexicon=AliasLexicon.from_artifacts(a.artifacts)
    model=ClinicalMentionExtractor(lexicon)
    if a.note:
        documents=[{"doc_id":a.note.stem,"text":a.note.read_text()}]
    else:
        documents=read(a.input)
    if len({d["doc_id"] for d in documents})!=len(documents):
        raise ValueError("duplicate document IDs")
    if a.output.exists():raise FileExistsError(a.output)
    def process():
        for n,d in enumerate(documents):
            result=model(d["text"],d["doc_id"])
            result["metadata"]={k:v for k,v in d.items() if k not in ("text","doc_id")}
            result["vocabulary"]={"normalized_aliases":len(lexicon.aliases),
                                  "medication_role_cuis":len(lexicon.medication_cuis),
                                  "artifact_hashes":lexicon.artifact_hashes}
            print(f"Extracted {n+1}/{len(documents)} documents; {len(result['mentions'])} candidate spans",flush=True)
            yield result
    write(a.output,process())


def link(a):
    from kg_selector.runtime import ConceptIndex
    from kg_selector.mention_grounding import sha256
    documents=read(a.input)
    if a.output.exists():raise FileExistsError(a.output)
    pins=json.loads((ROOT/"kg_selector/models.json").read_text())
    index=ConceptIndex(a.artifacts,pins["sapbert"]["revision"])
    mention_texts={};sentence_texts={}
    for d in documents:
        audit=d.get("metadata",{}).get("audit_sentence")
        d["link_scope"]="audit sentence only" if audit else "all mentions and sentences"
        for m in d["mentions"]:
            if audit and not (audit["start"]<=m["start"] and m["end"]<=audit["end"]):continue
            mention_texts.setdefault(m["link_text"],len(mention_texts))
        for s in d["sentences"]:
            if audit and not (s["start"]<audit["end"] and audit["start"]<s["end"]):continue
            sentence_texts.setdefault(s["text"],len(sentence_texts))
    all_texts=list(mention_texts)+list(sentence_texts)
    vectors=index.encode(all_texts)
    candidates=index.search(vectors,20)
    mention_candidates={text:candidates[i][:5] for text,i in mention_texts.items()}
    sentence_candidates={text:candidates[len(mention_texts)+i] for text,i in sentence_texts.items()}
    for d in documents:
        audit=d.get("metadata",{}).get("audit_sentence")
        for m in d["mentions"]:
            if audit and not (audit["start"]<=m["start"] and m["end"]<=audit["end"]):continue
            m["candidate_cuis"]=[{"cui":c,"score":score,"in_graph":index.graph.has_node(c)}
                                  for c,score in mention_candidates[m["link_text"]]]
            aliases=m["alias_cui_candidates"]
            if len(aliases)==1 and index.graph.has_node(aliases[0]):
                m["linked_cui"]=aliases[0];m["link_status"]="unique_exact_alias_in_supplied_vocabulary"
            else:
                m["link_status"]="unresolved_candidates_no_validated_acceptance_threshold"
        for s in d["sentences"]:
            if s["text"] in sentence_candidates:
                s["whole_sentence_cuis"]=[{"cui":c,"score":score} for c,score in sentence_candidates[s["text"]]]
        d["linker"]={"model":pins["sapbert"],"pooling":"pooler compatible with supplied index",
                     "mention_k":5,"whole_sentence_k":20,"neural_acceptance":"none; candidates only",
                     "input_sha256":sha256(a.input)}
    write(a.output,documents)
    print(f"Linked candidates for {len(mention_texts)} unique mention strings and {len(sentence_texts)} sentences",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("extract","link"))
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input",type=Path)
    group.add_argument("--note",type=Path)
    p.add_argument("--artifacts",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.stage=="link" and a.note:p.error("link requires extracted JSONL via --input")
    globals()[a.stage](a)


if __name__=="__main__":main()
