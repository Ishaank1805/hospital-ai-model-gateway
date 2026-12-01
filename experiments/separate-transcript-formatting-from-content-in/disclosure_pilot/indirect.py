"""Audit a synthetic timeline-size attribute with fixed-length masked views."""
import hashlib
import json
import math
import re
import random
from collections import Counter

from date_replay import DATE, PROVIDER, cases, requests

TOKEN = re.compile(r"[a-z]+|\d+")
controls = []
for case in cases:
    turns = requests(case)
    if len(turns) < 5:
        continue
    payloads = {"full_note": [], "chief_complaint_only": []}
    available = 0
    for _, note, question in turns[:5]:
        text = PROVIDER.sub("Provider: [provider]", note + "\n" + question)
        # Suppress exact date strings and avoid exposing rank-derived aliases.
        text = DATE.sub("[date]", text)
        assert not DATE.search(text)
        payloads["full_note"].append(text.lower())
        complaint = re.search(r"(?im)^CHIEF COMPLAINT:[ \t]*\n?([^\n]+)", text)
        short = complaint[1].strip() if complaint else ""
        available += bool(short)
        payloads["chief_complaint_only"].append(f"Chief complaint: {short}\n{DATE.sub('[date]',question)}".lower())
    fold = int(hashlib.sha256(case["patient_id"].encode()).hexdigest(), 16) % 5
    controls.append((fold, int(len(turns) >= 8), payloads, available))

def features(payloads, turns, mode):
    text=payloads[:turns]
    if mode=="words":
        return set(TOKEN.findall("\n".join(text)))
    result=set()
    for index,chunk in enumerate(text):
        result.update({f"bytes:{index}:{len(chunk.encode())//128}",
                       f"lines:{index}:{len(chunk.splitlines())//4}",
                       f"date_markers:{index}:{chunk.count('[date]')//2}",
                       f"digits:{index}:{sum(ch.isdigit() for ch in chunk)//8}"})
    return result

def crossfit(material, mode, labels):
    scores=[0.0]*len(labels)
    for fold in range(5):
        train=[i for i,row in enumerate(controls) if row[0]!=fold]
        held=[i for i,row in enumerate(controls) if row[0]==fold]
        counts=Counter(labels[i] for i in train)
        prior=(counts[1]+1)/(len(train)+2)
        terms=Counter(word for i in train for word in material[i])
        vocab={word for word,n in terms.items() if n>=5}
        frequencies=[Counter(word for i in train if labels[i]==part for word in material[i]&vocab)
                     for part in (0,1)]
        for index in held:
            odds=math.log(prior/(1-prior))
            if mode!="prior":
                for word in sorted(material[index]&vocab):
                    p0=(frequencies[0][word]+1)/(counts[0]+2)
                    p1=(frequencies[1][word]+1)/(counts[1]+2)
                    odds+=math.log(p1/p0)/10
            scores[index]=odds
    return scores

def auc(scores, labels):
    positive=[score for score,y in zip(scores,labels) if y]
    negative=[score for score,y in zip(scores,labels) if not y]
    return sum((a>b)+.5*(a==b) for a in positive for b in negative)/(len(positive)*len(negative))

labels=[y for _,y,_,_ in controls]
rng=random.Random(403)
permutations=[rng.sample(labels,len(labels)) for _ in range(99)]
for turns in (3,5):
    for view in ("full_note","chief_complaint_only"):
        for mode in ("prior","metadata","words"):
            material=[features(row[view],turns,mode) for _,_,row,_ in controls]
            scores=crossfit(material,mode,labels)
            probabilities=[1/(1+math.exp(-max(-30,min(30,s)))) for s in scores]
            observed=auc(scores,labels)
            # Refit inside each permutation; permute at the patient unit.
            null=[auc(crossfit(material,mode,y),y) for y in permutations]
            print(json.dumps({"turns":turns,"view":view,"auditor":mode,"patients":len(labels),
                              "auroc":observed,"brier":sum((p-y)**2 for p,y in zip(probabilities,labels))/len(labels),
                              "permutation_p":(1+sum(value>=observed for value in null))/100}),flush=True)
