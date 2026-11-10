"""Mention/concept-set retrieval; inputs never contain task labels or answers."""
from collections import Counter
import math
import re

from .mention_grounding import normalized
from .refinement import content_words, query_intent, repetition_similarity
from .selection import category_indices, graph_weights, lexical_scores

POLICIES = {
    "mention65": {"terminology": .65, "broad": .65, "other": .65},
    "mention70": {"terminology": .70, "broad": .70, "other": .70},
    "adaptive90": {"terminology": .20, "broad": .90, "other": .70},
    "adaptive95": {"terminology": .15, "broad": .95, "other": .65},
}
_GENERIC = set("patient patients condition conditions history disease diseases diagnosis treatment hospital clinical medical note documentation record discharge question reason finding findings result results admission day year years month months".split())
_CATEGORIES = {"medicine": r"\b(?:medications?|medicines?|meds|prescriptions?)\b",
               "lab": r"\b(?:labs?|laboratory(?: results?)?|lab results?)\b",
               "diagnosis": r"\bdiagnos(?:is|es)\b", "history":r"\b(?:medical )?history\b",
               "vitals":r"\b(?:vitals?|vital signs?)\b", "symptom":r"\bsymptoms?\b"}
_REQUEST = set("please show list give get tell me my the all current currently patient's patient patients and or of for what which are is were was do does have has their his her available recorded documented review provide a an can you latest recent results records information about".split())


def pure_categories(question):
    rest = question.lower()
    found = []
    for name, pattern in _CATEGORIES.items():
        if re.search(pattern, rest):
            found.append(name); rest = re.sub(pattern, " ", rest)
    return found if found and set(re.findall(r"[a-z']+",rest)) <= _REQUEST else []


def clinical_mention(m):
    text = normalized(m["link_text"])
    if not text or text in _GENERIC or len(text.split()) > 12:
        return False
    ner = bool(set(m["sources"]) - {"dictionary"})
    abbreviation = m["text"].isupper() and 2 <= len(m["text"]) <= 12
    return ner or abbreviation


def candidate_weights(m):
    """Retrieval weights only: these do not resolve a mention to a clinical fact."""
    if not clinical_mention(m):
        return {}
    weights = {c["cui"]: max(0., min(1., (c["score"]-.65)/.35))
               for c in m.get("candidate_cuis", [])[:3] if c["score"] >= .75 and c.get("in_graph", True)}
    aliases = m["alias_cui_candidates"]
    if len(aliases) == 1:
        weights[aliases[0]] = 1.
    # Ambiguous names remain alternatives, never hard clinical assignments.
    elif 1 < len(aliases) <= 3:
        for cui in aliases:
            weights[cui] = max(weights.get(cui,0.), .5)
    return weights


def features(note_doc, query_doc, neighbors):
    sentences = note_doc["sentences"]
    concepts = [dict() for _ in sentences]
    for m in note_doc["mentions"]:
        for cui, weight in candidate_weights(m).items():
            target = concepts[m["sentence_id"]]
            target[cui] = max(target.get(cui,0.), weight)
    groups = []
    for m in query_doc["mentions"]:
        weights = candidate_weights(m)
        if weights and weights not in groups:
            groups.append(weights)
    df = Counter(c for row in concepts for c in row)
    idf = lambda c: math.log(1+len(sentences)/(1+df[c]))
    expansions = [graph_weights(g,neighbors,depth=1,max_neighbors=32) for g in groups]
    direct, graph, coverage = [], [], []
    for row in concepts:
        d, g, covered = [], [], []
        for i, (query, expanded) in enumerate(zip(groups,expansions)):
            denom = max((idf(c) for c in query), default=1.) or 1.
            a = max((qw*row.get(c,0.)*idf(c)/denom for c,qw in query.items()),default=0.)
            b = max((qw*row.get(c,0.)*idf(c)/denom for c,qw in expanded.items() if c not in query),default=0.)
            d.append(min(1.,a));g.append(min(1.,b))
            if a > .25: covered.append(i)
        direct.append(sum(d)/max(1,len(d))); graph.append(sum(g)/max(1,len(g))); coverage.append(covered)
    question = query_doc["text"]
    lexical = lexical_scores([s["text"] for s in sentences],question)
    return {"spans":[[s["start"],s["end"]] for s in sentences],
            "direct":direct,"graph":graph,"lexical":lexical,"concept_coverage":coverage,
            "query_concept_groups":groups,"sentence_concepts":concepts,
            "query_intent":query_intent(question),"pure_categories":pure_categories(question),
            "grounding_scope":"Alternative CUI retrieval weights; context flags retained separately, no asserted patient concepts"}


def select(note, question, f, count_tokens, policy, use_graph=True, lexical_only=False):
    spec = POLICIES[policy]
    fraction = spec[query_intent(question)]
    spans = f["spans"]
    if len(spans) != len(f["direct"]) or any(not 0 <= a < b <= len(note) for a,b in spans):
        raise ValueError("invalid sentence feature spans")
    required = category_indices(note,spans,f["pure_categories"]) if f["pure_categories"] else []
    fallback = None
    if f["pure_categories"] and not required:
        fallback = "broad_category_without_reliable_headings"
    if not spans:
        fallback = "no_sentences"
    if fallback:
        return {"context":note,"spans":[[0,len(note)]] if note else [],"fallback":fallback,
                "tokens":count_tokens(note),"fraction":1.,"over_budget":False}
    texts = [note[a:b] for a,b in spans]
    scores = [l if lexical_only else .45*d+.35*l+(.20*g if use_graph else 0.)
              for d,l,g in zip(f["direct"],f["lexical"],f["graph"])]
    if any(not math.isfinite(s) for s in scores):
        raise ValueError("non-finite mention score")
    # A small adjacency bonus preserves narrative support without embedding sentences.
    base = list(scores)
    scores = [s+.10*max(base[max(0,i-1):i]+base[i+1:i+2],default=0.) for i,s in enumerate(base)]
    budget = max(1,int(count_tokens(note)*fraction))
    chosen, covered = set(required), set()
    query_words = content_words(question)
    seen_words = set()
    candidates = set(range(len(spans))) if not required else set()
    while candidates:
        def marginal(i):
            new_concepts = set(f["concept_coverage"][i])-covered
            new_words = (content_words(texts[i]) & query_words)-seen_words
            novelty = 0. if lexical_only else len(new_concepts)/max(1,len(f["query_concept_groups"]))
            lexical_novelty = len(new_words)/max(1,len(query_words))
            redundancy = max((repetition_similarity(texts[i],texts[j]) for j in chosen),default=0.)
            return scores[i]+.15*novelty+.10*lexical_novelty-.10*redundancy
        i = min(candidates,key=lambda j:(-marginal(j),j))
        candidates.remove(i)
        trial = chosen | {i}
        text = "\n".join(texts[j] for j in sorted(trial))
        if not chosen or count_tokens(text) <= budget:
            chosen = trial; covered.update(f["concept_coverage"][i]); seen_words.update(content_words(texts[i]) & query_words)
    kept = [spans[i] for i in sorted(chosen)]
    context = "\n".join(note[a:b] for a,b in kept)
    return {"context":context,"spans":kept,"tokens":count_tokens(context),"budget":budget,
            "over_budget":count_tokens(context)>budget,"fallback":fallback,"fraction":fraction,
            "policy":policy,"scores":scores,"use_graph":use_graph,"lexical_only":lexical_only}
