"""Mention/concept-set retrieval; inputs never contain task labels or answers."""
from collections import Counter
import math
import re

from .mention_grounding import normalized
from .refinement import content_words, query_intent, repetition_similarity
from .selection import HEADINGS, category_indices, graph_weights, lexical_scores

POLICIES = {
    "mention65": {"terminology": .65, "broad": .65, "other": .65},
    "mention70": {"terminology": .70, "broad": .70, "other": .70},
    "adaptive90": {"terminology": .20, "broad": .90, "other": .70},
    "adaptive95": {"terminology": .15, "broad": .95, "other": .65},
    "literal65": {"terminology": .65, "broad": .65, "other": .65, "literal":True},
    "focus65": {"terminology": .65, "broad": .65, "other": .65, "literal":True, "focus":True},
    "focus95": {"terminology": .15, "broad": .95, "other": .65, "literal":True, "focus":True},
    "conservative65": {"terminology": .65, "broad": .65, "other": .65, "literal":True, "focus":True, "conservative":True},
    "conservative63": {"terminology": .65, "broad": .63, "other": .63, "literal":True, "focus":True, "conservative":True},
    "conservative60": {"terminology": .65, "broad": .60, "other": .60, "literal":True, "focus":True, "conservative":True},
}
_GENERIC = set("patient patients condition conditions history disease diseases diagnosis treatment hospital clinical medical note documentation record discharge question reason finding findings result results admission day year years month months".split())
_CATEGORIES = {"recommended_labs":r"\b(?:recommended|suggested|planned)\s+(?:laboratory tests?|labs?|tests?|investigations)\b",
               "medicine": r"\b(?:medications?|medicines?|meds|prescriptions?)\b",
               "lab": r"\b(?:labs?|laboratory(?: results?)?|lab results?)\b",
               "diagnosis": r"\bdiagnos(?:is|es)\b", "history":r"\b(?:medical )?history\b",
               "vitals":r"\b(?:vital signs?|vitals?)\b", "symptom":r"\bsymptoms?\b",
               "demographics":r"\b(?:demographics?|patient information|personal information)\b",
               "discharge":r"\bdischarge(?: instructions?| plan| summary)?\b",
               "comorbidity":r"\bcomorbidit(?:y|ies)\b",
               "comment":r"\b(?:comments?|clinical notes?)\b"}
_REQUEST = set("please show list give get tell me my the all current currently patient's patient patients and or of for what which are is were was do does have has their his her available recorded documented review provide a an can you latest recent result results record records information info details about include display retrieve in from this these your only just complete full entire".split())
_ABBREVIATION = re.compile(r"\b(?:abbreviat\w*|acronym\w*|expand\w*|stand(?:s)?\s+for)\b",re.I)
_IDENTIFIER = re.compile(r"\b[A-Za-z][A-Za-z0-9/-]{1,15}\b")
_HEADER_WORDS = set("PATIENT NAME MEDICAL RECORD NUMBER ADMISSION DISCHARGE SUMMARY HOSPITAL COURSE DIAGNOSIS DIAGNOSES MEDICATIONS HISTORY ALLERGIES FOLLOW FOLLOWUP INSTRUCTIONS LABORATORY RESULTS ASSESSMENT PLAN PHYSICAL EXAMINATION PROCEDURES RECOMMENDATIONS NONE UNKNOWN REDACTED INSERT DATE THE AND WHAT WHICH DOES STAND FOR MEAN SHOW NOTES EMR EHR".split())
_FACETS = {
    "procedure": (r"\b(?:procedur\w*|surg\w*|operat\w*)\b",r"(?:surgical )?(?:procedures?|operations?|interventions?|surgery)(?: performed| details)?"),
    "treatment": (r"\b(?:treat\w*|therap\w*|manage\w*|medicat\w*|drug\w*|dose\w*)\b",r"(?:discharge |current )?(?:treatment|therapy|management|medications?|medicines?)"),
    "followup": (r"\b(?:recover\w*|follow[ -]?up|outcome\w*|complicat\w*)\b",r"(?:follow[ -]?up|outcomes?|recovery|postoperative course|discharge (?:plan|instructions))(?: care| appointments?)?"),
    "diagnosis": (r"\b(?:diagnos\w*|investigat\w*|tests?|labs?|imag\w*)\b",r"(?:(?:discharge|final|admission) )?(?:diagnos(?:is|es)|investigations|imaging|laboratory(?: results)?|labs?|diagnostic workup)")}


def identifiers(text):
    return list(dict.fromkeys(m.group() for m in _IDENTIFIER.finditer(text)
                             if m.group().upper() not in _HEADER_WORDS and
                             (sum(c.isupper() for c in m.group())>=2 or
                              (any(c.isdigit() for c in m.group()) and any(c.isupper() for c in m.group())))))


def literal_hit(text,term):
    flags=0 if len(term)<=2 else re.I
    return bool(re.search(r"(?<!\w)"+re.escape(term)+r"(?!\w)",text,flags))


def terminology_spans(note_doc,question):
    if query_intent(question)!="terminology" or not _ABBREVIATION.search(question):
        return [],None
    terms=identifiers(question)
    broad=not terms or bool(re.search(r"\b(?:which|what)\s+(?:(?:are|were|the|medical|all)\s+)*(?:abbreviations|acronyms|abbreviated)\b",question,re.I))
    targets=identifiers(note_doc["text"]) if broad else terms
    selected={s["sentence_id"] for s in note_doc["sentences"] if any(literal_hit(s["text"],t) for t in targets)}
    for m in note_doc["mentions"]:
        definition=m.get("abbreviation_definition_span")
        if definition and any(literal_hit(m["text"],t) for t in targets):
            selected.update(s["sentence_id"] for s in note_doc["sentences"] if s["start"]<=definition[0] and definition[1]<=s["end"])
    return sorted(selected),"all_abbreviations" if broad else "specific_abbreviation"


def focus_scores(note_doc,question):
    requested=[name for name,(pattern,_) in _FACETS.items() if re.search(pattern,question,re.I)]
    if note_doc.get("record_sections") is not None:
        field_facets={"medicine":{"treatment"},"lab":{"diagnosis"},"recommended_labs":{"diagnosis"},
                      "vitals":{"diagnosis"},"diagnosis":{"diagnosis"},"discharge":{"followup"}}
        return [float(bool(set(requested)&field_facets.get(r["category"],set()))) for r in note_doc["record_sections"]]
    headers=list(re.finditer(r"(?m)^[ \t]*(?:\d+[.)]\s*)?(?P<name>[A-Za-z][A-Za-z /-]{0,60}):[ \t]*$",note_doc["text"]))
    ranges=[]
    for i,h in enumerate(headers):
        if any(re.fullmatch(_FACETS[name][1],h["name"].strip(),re.I) for name in requested):
            ranges.append((h.end(),headers[i+1].start() if i+1<len(headers) else len(note_doc["text"])))
    return [float(any(s["start"]<b and a<s["end"] for a,b in ranges)) for s in note_doc["sentences"]]


def render(note,spans,chosen,preserve_layout):
    kept=[]
    for i in sorted(chosen):
        a,b=spans[i]
        if preserve_layout and kept and not note[kept[-1][1]:a].strip():
            kept[-1][1]=b
        else:kept.append([a,b])
    return kept,"\n".join(note[a:b] for a,b in kept)


def pure_categories(question):
    rest = question.lower()
    all_record=r"\b(?:(?:all|entire|complete|full)\s+)?(?:(?:my|the)\s+)?(?:(?:medical|clinical|hospital)\s+)?(?:records?|emr|chart)\b"
    if re.search(all_record,rest) and set(re.findall(r"[a-z']+",re.sub(all_record," ",rest))) <= _REQUEST:
        return ["all_records"]
    found = []
    for name, pattern in _CATEGORIES.items():
        if re.search(pattern, rest):
            found.append(name); rest = re.sub(pattern, " ", rest)
    return found if found and set(re.findall(r"[a-z']+",rest)) <= _REQUEST else []


def broad_record_spans(note,categories):
    """Explicit record/section boundaries; no guessing a clinical entity's category."""
    patterns={**HEADINGS,"discharge":r"discharge(?: instructions?| plan)?"}
    headings=[]
    for h in re.finditer(r"(?m)^[ \t]*(?:\d+[.)]\s*)?(?P<name>[A-Za-z][A-Za-z /_-]{0,60}):[ \t]*(?P<body>[^\n]*)$",note):
        name=h["name"].strip()
        category=next((c for c,p in patterns.items() if re.fullmatch(p,name,re.I)),None)
        if category or not h["body"].strip():headings.append((h.start(),category))
    result=[]
    for i,(start,category) in enumerate(headings):
        if category in categories:
            end=headings[i+1][0] if i+1<len(headings) else len(note)
            end=len(note[:end].rstrip())
            if end>start:result.append([start,end])
    return result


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
    if note_doc.get("record_sections") is not None:
        units=[{"sentence_id":i,"start":r["start"],"end":r["end"],"text":note_doc["text"][r["start"]:r["end"]]}
               for i,r in enumerate(note_doc["record_sections"])]
        mentions=[]
        for m in note_doc["mentions"]:
            unit=next((u for u in units if u["start"]<=m["start"] and m["end"]<=u["end"]),None)
            if unit is not None:mentions.append({**m,"sentence_id":unit["sentence_id"]})
        note_doc={**note_doc,"sentences":units,"mentions":mentions}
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
    required,term_scope=terminology_spans(note_doc,question)
    short=[t for t in identifiers(question) if len(t)<=2]
    return {"spans":[[s["start"],s["end"]] for s in sentences],
            "direct":direct,"graph":graph,"lexical":lexical,"concept_coverage":coverage,
            "query_concept_groups":groups,"sentence_concepts":concepts,
            "query_intent":query_intent(question),"pure_categories":pure_categories(question),
            "literal":[sum(literal_hit(s["text"],t) for t in short)/max(1,len(short)) for s in sentences],
            "terminology_required":required,"terminology_scope":term_scope,"focus":focus_scores(note_doc,question),
            "record_sections":note_doc.get("record_sections"),
            "source_unit":"typed_record" if note_doc.get("record_sections") is not None else "clinical_sentence",
            "grounding_scope":"Alternative CUI retrieval weights; context flags retained separately, no asserted patient concepts"}


def select(note, question, f, count_tokens, policy, use_graph=True, lexical_only=False):
    spec = POLICIES[policy]
    conservative=spec.get("conservative",False)
    specific=conservative and f["terminology_scope"]=="specific_abbreviation"
    if specific:spec=POLICIES["mention65"]
    fraction = spec[query_intent(question)]
    spans = f["spans"]
    if len(spans) != len(f["direct"]) or any(not 0 <= a < b <= len(note) for a,b in spans):
        raise ValueError("invalid sentence feature spans")
    required = category_indices(note,spans,f["pure_categories"]) if f["pure_categories"] else []
    fallback = None
    if conservative and f["pure_categories"]:
        categories=f["pure_categories"]
        if categories==["all_records"]:
            fallback="all_records_requested"
        elif "discharge" in categories and re.search(r"\bdischarge summary\b",question,re.I) and not re.search(r"(?m)^discharge:",note):
            fallback="whole_discharge_document_requested"
        else:
            explicit=f.get("record_sections")
            if explicit is not None and any(not 0<=r["start"]<r["end"]<=len(note) for r in explicit):
                raise ValueError("invalid structured record offsets")
            records=([[r["start"],r["end"]] for r in explicit if r["category"] in categories]
                     if explicit is not None else broad_record_spans(note,categories))
            if records:
                context="\n".join(note[a:b] for a,b in records);tokens=count_tokens(context);budget=max(1,int(count_tokens(note)*fraction))
                return {"context":context,"spans":records,"tokens":tokens,"budget":budget,"over_budget":tokens>budget,
                        "fallback":None,"fraction":fraction,"policy":policy,"selection_scope":"explicit_requested_record_categories"}
            fallback="broad_category_without_reliable_headings"
    if f["pure_categories"] and not required and not fallback:
        fallback = "broad_category_without_reliable_headings"
    if not spans:
        fallback = "no_sentences"
    if conservative and f["terminology_scope"]=="all_abbreviations":
        fallback="broad_terminology_requires_full_record"
    if specific and not f["terminology_required"]:
        fallback="terminology_without_literal_record_anchor"
    if spec.get("literal") and f["terminology_scope"]:
        required=f["terminology_required"]
        if not required:fallback="terminology_without_literal_record_anchor"
    if fallback:
        return {"context":note,"spans":[[0,len(note)]] if note else [],"fallback":fallback,
                "tokens":count_tokens(note),"fraction":1.,"over_budget":False,"policy":policy}
    texts = [note[a:b] for a,b in spans]
    scores = [(.35*l if spec.get("literal") else l) if lexical_only else .45*d+.35*l+(.20*g if use_graph else 0.)
              for d,l,g in zip(f["direct"],f["lexical"],f["graph"])]
    if spec.get("literal"):
        scores=[s+.50*l for s,l in zip(scores,f["literal"])]
    if spec.get("focus"):
        scores=[s+.35*v for s,v in zip(scores,f["focus"])]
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
        _,text=render(note,spans,trial,spec.get("literal",False))
        if not chosen or count_tokens(text) <= budget:
            chosen = trial; covered.update(f["concept_coverage"][i]); seen_words.update(content_words(texts[i]) & query_words)
    kept,context=render(note,spans,chosen,spec.get("literal",False))
    if specific and any(literal_hit(note,t) and not literal_hit(context,t) for t in identifiers(question)):
        return {"context":note,"spans":[[0,len(note)]] if note else [],"tokens":count_tokens(note),
                "fallback":"specific_abbreviation_anchor_not_retained","fraction":1.,"over_budget":False,"policy":policy}
    return {"context":context,"spans":kept,"tokens":count_tokens(context),"budget":budget,
            "over_budget":count_tokens(context)>budget,"fallback":fallback,"fraction":fraction,
            "policy":policy,"scores":scores,"use_graph":use_graph,"lexical_only":lexical_only}
