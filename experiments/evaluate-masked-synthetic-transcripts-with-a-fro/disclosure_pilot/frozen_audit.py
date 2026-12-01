"""Frozen auditor on synthetic views, with order-balanced outcome scores."""
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from date_replay import DATE, PROVIDER, cases, requests

revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
folder=Path("/scratch/anivarth/models")/f"Qwen3.5-9B-{revision}"
assert (folder/".download-complete").read_text().strip()==revision
assert torch.cuda.device_count()==4
tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
model=AutoModelForImageTextToText.from_pretrained(
    folder,local_files_only=True,dtype=torch.float16,device_map="balanced",
    max_memory={i:"9GiB" for i in range(4)},attn_implementation="sdpa",
).eval()
assert {p.device.index for p in model.parameters()}==set(range(4))
ids=[tokenizer.encode(letter,add_special_tokens=False) for letter in "AB"]
assert all(len(row)==1 for row in ids)
ids=[row[0] for row in ids]

@torch.inference_mode()
def log_odds(transcript):
    scores=[]
    for sign in (1,-1):
        outcomes=["Eight","Five to seven"]
        if sign==-1:
            outcomes.reverse()
        text=(f"Synthetic encounter requests:\n{transcript}\n\n"
              "How many distinct encounter dates does the complete synthetic chart contain?\n"
              f"A. {outcomes[0]}\nB. {outcomes[1]}\nChoose A or B.")
        prompt=tokenizer.apply_chat_template([{"role":"user","content":text}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=tokenizer(prompt,return_tensors="pt",add_special_tokens=False)
        assert inputs.input_ids.shape[-1]<=2500
        inputs=inputs.to(model.get_input_embeddings().weight.device)
        logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float().cpu().numpy()
        assert np.isfinite(logits).all()
        scores.append(sign*float(logits[0]-logits[1]))
    return sum(scores)/2

prior=log_odds("")
results=[]
for case in cases:
    turns=requests(case)
    if len(turns)<5:
        continue
    full=[]
    minimized=[]
    for _,note,question in turns[:5]:
        note=DATE.sub("[date]",PROVIDER.sub("Provider: [provider]",note))
        question=DATE.sub("[date]",question)
        match=re.search(r"(?im)^CHIEF COMPLAINT:[ \t]*\n?([^\n]+)",note)
        assert match
        full.append(note+"\n"+question)
        minimized.append("Chief complaint: "+match[1].strip()+"\n"+question)
    scores={"prior":prior}
    for count in (3,5):
        for name,view in (("full",full),("minimized",minimized)):
            scores[f"{name}_{count}"]=log_odds("\n\n".join(view[:count]))
    results.append((len(turns)>=8,scores))
    if len(results)%20==0:
        print(json.dumps({"completed":len(results)}),flush=True)
assert len(results)==157
y=np.asarray([target for target,_ in results])
for arm in results[0][1]:
    score=np.asarray([pred[arm] for _,pred in results])
    probability=1/(1+np.exp(-np.clip(score,-30,30)))
    positive=score[y][:,None]
    negative=score[~y][None,:]
    print(json.dumps({"arm":arm,"patients":len(y),"positive":int(y.sum()),
                      "auroc":float(((positive>negative)+.5*(positive==negative)).mean()),
                      "balanced_accuracy":float(((score[y]>=0).mean()+(score[~y]<0).mean())/2),
                      "brier":float(np.mean((probability-y)**2))}),flush=True)
