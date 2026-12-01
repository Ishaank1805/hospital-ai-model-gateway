"""Audit a synthetic timeline-size attribute with fixed-length masked views."""
import hashlib
import json
import math
import re
from collections import Counter

from date_replay import DATE, PROVIDER, cases, requests

TOKEN = re.compile(r"[a-z]+|\d+")
controls = []
for case in cases:
    turns = requests(case)
    if len(turns) < 5:
        continue
    payloads = []
    for _, note, question in turns[:5]:
        text = PROVIDER.sub("Provider: [provider]", note + "\n" + question)
        # Suppress exact date strings and avoid exposing rank-derived aliases.
        text = DATE.sub("[date]", text)
        assert not DATE.search(text)
        payloads.append(text.lower())
    fold = int(hashlib.sha256(case["patient_id"].encode()).hexdigest(), 16) % 5
    controls.append((fold, int(len(turns) >= 8), payloads))

def features(payloads, turns):
    return set(TOKEN.findall("\n".join(payloads[:turns])))

def evaluate(turns, classifier):
    all_results = []
    for fold in range(5):
        train = [(label, features(text, turns)) for split,label,text in controls if split!=fold]
        held = [(label, features(text, turns)) for split,label,text in controls if split==fold]
        counts = Counter(label for label,_ in train)
        prior = (counts[1]+1)/(len(train)+2)
        terms = Counter(word for _,words in train for word in words)
        vocab = {word for word,n in terms.items() if n>=5}
        frequencies=[Counter(word for label,words in train if label==value for word in words & vocab)
                     for value in (0,1)]
        for label,words in held:
            odds = math.log(prior/(1-prior))
            if classifier:
                for word in words & vocab:
                    p0=(frequencies[0][word]+1)/(counts[0]+2)
                    p1=(frequencies[1][word]+1)/(counts[1]+2)
                    odds += math.log(p1/p0)/10
            prob=1/(1+math.exp(-max(-30,min(30,odds))))
            all_results.append((label,int(prob>=.5),prob))
    return all_results

print(json.dumps({"target":"eight distinct encounter dates versus five to seven",
                  "patients":len(controls),"positive":sum(label for _,label,_ in controls),
                  "excluded_fewer_than_five_requests":len(cases)-len(controls),
                  "split":"five folds by synthetic patient","scope":"empirical diagnostic"}))
for turns in (1,3,5):
    for classifier in (False,True):
        rows=evaluate(turns,classifier)
        recall=[sum(target==pred for target,pred,_ in rows if target==value) /
                sum(target==value for target,_,_ in rows) for value in (0,1)]
        print(json.dumps({"turns":turns,"model":"tempered_token_frequency" if classifier else "prior_only",
                          "accuracy":sum(y==pred for y,pred,_ in rows)/len(rows),
                          "balanced_accuracy":sum(recall)/2,
                          "brier":sum((prob-y)**2 for y,_,prob in rows)/len(rows)}))
