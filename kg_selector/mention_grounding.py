"""CPU mention/context prototype, isolated from the frozen QA selectors."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import pickle
import re

ROOT = Path(__file__).resolve().parents[1]
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_PREFIX = re.compile(r"^(?:no\s+(?:evidence|signs?)\s+of\s+|evidence\s+of\s+|no\s+(?!change\b)|possible\s+|suspected\s+|probable\s+|(?:family\s+)?history\s+of\s+)", re.I)
_GENERIC = {"patient", "patients", "family", "mother", "father", "clinical", "history", "hospital", "record",
            "medical history", "family history", "family history of", "treatment", "increased", "decreased",
            "restarting", "stopping", "starting", "continued", "stopped", "stable"}
_ACTIONS = {"stop":"stop","stopped":"stop","stopping":"stop","discontinue":"stop","discontinued":"stop",
            "hold":"hold","held":"hold","withhold":"hold","withheld":"hold",
            "start":"start","started":"start","starting":"start","initiated":"start",
            "resume":"resume","resumed":"resume","restarting":"resume","restart":"resume",
            "continue":"continue","continued":"continue","taking":"take","takes":"take"}
_VERBS = re.compile(r"\b(?:"+"|".join(sorted(_ACTIONS,key=len,reverse=True))+r")\b",re.I)
_AUX = re.compile(r"^\s*(?:(?:was|were|is|are|has|had|been|being|be|temporarily|not|never|to|the)\s*)*$",re.I)
_CONTRACTED_NEGATION = re.compile(r"\b(\w+)n['’]t\b",re.I)
_PROPOSED = re.compile(r"\b(?:consider|considered|considering|plan|plans|planned|planning|might|if|should|recommend|recommends|recommended|recommending)\b|\bmay\s+(?:be|have|need|start|stop|hold|resume|continue)\b",re.I)
_ISO = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_RELATIVE = re.compile(r"\b(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days?|weeks?|months?|years?)(?:\s+ago)?|today|yesterday|tomorrow|day\s+\d+)\b",re.I)


def normalized(text):
    return " ".join(m.group().casefold() for m in _WORDS.finditer(text))


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


class AliasLexicon:
    def __init__(self, vocabulary, medication_cuis=()):
        aliases=defaultdict(set)
        lengths=defaultdict(set)
        for cui, entries in vocabulary.items():
            for _,name in entries:
                key=normalized(name)
                if not key or key in _GENERIC:
                    continue
                aliases[key].add(cui)
        self.aliases={key:tuple(sorted(values)) for key,values in aliases.items()}
        for key in self.aliases:
            parts=key.split();lengths[parts[0]].add(len(parts))
        self.lengths={key:tuple(sorted(values,reverse=True)) for key,values in lengths.items()}
        self.medication_cuis=set(medication_cuis)

    @classmethod
    def from_artifacts(cls, directory):
        directory=Path(directory)
        expected=json.loads((ROOT/"kg_selector/artifacts.json").read_text())
        names=("sm_t047_cui_aui_eng.pkl","SNOMED_CUI_MAJID_Graph_wSelf.pkl")
        for name in names:
            if sha256(directory/name)!=expected[name]:
                raise ValueError(f"unrecognized vocabulary/graph artifact: {name}")
        # These are the pinned, trusted project artifacts, not uploaded arbitrary pickle data.
        with (directory/names[1]).open("rb") as f:
            graph=pickle.load(f)
        medication=set()
        for a,b,attrs in graph.edges(data=True):
            if attrs.get("label") in {"active ingredient of","has precise active ingredient"}:
                medication.update((a,b))
        del graph
        with (directory/names[0]).open("rb") as f:
            vocabulary=pickle.load(f)
        result=cls(vocabulary,medication)
        result.artifact_hashes={name:expected[name] for name in names}
        return result

    def find(self,text,offset=0):
        words=list(_WORDS.finditer(text))
        for i,first in enumerate(words):
            for size in self.lengths.get(first.group().casefold(),()):
                if i+size>len(words):
                    continue
                start,end=first.start(),words[i+size-1].end()
                surface=text[start:end]
                if re.search(r"[,;!?\n]|(?<!\d)\.|\.(?!\d)",surface):
                    continue
                if len(normalized(surface))<3 and not (surface.isupper() and len(surface)>=2):
                    continue
                values=self.aliases.get(normalized(surface))
                if values:
                    yield start+offset,end+offset,values


def time_expressions(text,offset):
    result=[]
    for match in _ISO.finditer(text):
        try:
            value=date.fromisoformat(match.group()).isoformat()
        except ValueError:
            value=None
        result.append({"text":match.group(),"start":offset+match.start(),"end":offset+match.end(),
                       "kind":"explicit_iso_date","normalized":value})
    for match in _RELATIVE.finditer(text):
        result.append({"text":match.group(),"start":offset+match.start(),"end":offset+match.end(),
                       "kind":"relative_literal","normalized":None})
    return sorted(result,key=lambda r:r["start"])


def medication_events(text,start,end,sentence_start,sentence_end,eligible):
    """Literal action candidates, not a reconstructed current medication list."""
    if not eligible:
        return []
    result=[]
    for cue in _VERBS.finditer(text,sentence_start,sentence_end):
        if cue.end()<=start:
            middle=text[cue.end():start]
        elif cue.start()>=end:
            middle=text[end:cue.start()]
        else:
            continue
        expand=lambda m:{"ca":"can","wo":"will","sha":"shall"}.get(m[1].casefold(),m[1])+" not"
        middle=_CONTRACTED_NEGATION.sub(expand,middle)
        # shortcut: auxiliary-only gaps; add tested dose grammar before linking actions across other tokens.
        if not _AUX.fullmatch(middle):
            continue
        clause_start=max(text.rfind(";",sentence_start,min(start,cue.start())),sentence_start-1)+1
        clause_end=text.find(";",max(end,cue.end()),sentence_end)
        if clause_end<0:clause_end=sentence_end
        clause=text[clause_start:clause_end]
        before_cue=_CONTRACTED_NEGATION.sub(expand,text[clause_start:cue.start()])
        if re.search(r"\b(?:not|never)\b",middle,re.I) or re.search(r"\b(?:not|never)\s+(?:(?:be|been|being)\s+)?$",before_cue,re.I):
            factuality="negated"
        elif _PROPOSED.search(clause):
            factuality="proposed_or_conditional"
        elif cue.group().casefold() in {"stop","hold","withhold","discontinue","start","resume","restart","continue"}:
            factuality="instruction"
        elif cue.group().casefold() in {"stopping","starting","restarting"}:
            factuality="unresolved"
        else:
            factuality="reported"
        event_time=None
        after=text[cue.end():clause_end]
        date_match=re.match(r"\s+on\s+(\d{4}-\d{2}-\d{2})\b",after,re.I)
        if date_match:
            event_time=time_expressions(date_match.group(1),cue.end()+date_match.start(1))[0]
        result.append({"action":_ACTIONS[cue.group().casefold()],"factuality":factuality,
                       "cue":{"text":cue.group(),"start":cue.start(),"end":cue.end()},
                       "event_time":event_time,"rule":"direct-action-adjacency-v1"})
    return result


def match_grounded_sentences(document, expanded_concepts):
    """Match accepted concepts; retain negative/uncertain evidence and original text."""
    result = []
    for sentence in document["sentences"]:
        if document["text"][sentence["start"]:sentence["end"]] != sentence["text"]:
            raise ValueError("sentence offsets do not match source")
        mentions = [m for m in document["mentions"]
                    if m["sentence_id"] == sentence["sentence_id"]
                    and m.get("linked_cui") in expanded_concepts]
        concepts = sorted({m["linked_cui"] for m in mentions})
        if concepts:
            result.append({**sentence, "matched_concepts": concepts,
                           "score": sum(expanded_concepts[c] for c in concepts),
                           "matched_mentions": mentions})
    return result


class ClinicalMentionExtractor:
    def __init__(self, lexicon=None):
        import spacy,scispacy,scispacy.abbreviation,medspacy
        from medspacy.context import ConText,ConTextRule
        from loguru import logger
        logger.disable("PyRuSH")
        spacy.require_cpu()
        self.nlp=spacy.load("en_core_sci_sm",disable=["parser"])
        self.nlp.add_pipe("medspacy_pyrush",last=True)
        self.nlp.add_pipe("abbreviation_detector",last=True)
        self.typed=spacy.load("en_ner_bc5cdr_md")
        self.lexicon=lexicon
        self.context=ConText(self.nlp,input_span_type="group",span_group_name="kg_mentions")
        self.context.add([ConTextRule("may have","POSSIBLE_EXISTENCE",direction="FORWARD"),
                          ConTextRule("consider","HYPOTHETICAL",direction="FORWARD"),
                          ConTextRule("plan to","HYPOTHETICAL",direction="FORWARD")])
        self.identity={"device":"cpu","components":{p:version(p) for p in
                       ("spacy","scispacy","medspacy","en-core-sci-sm","en-ner-bc5cdr-md")},
                       "scope":"Candidate mentions, rule-based context, literal time/action cues; no validated clinical state inference"}

    def __call__(self,text,doc_id=""):
        from spacy.tokens import Span
        doc=self.nlp(text)
        typed=self.typed(text)
        sentences=[s for s in doc.sents if s.text.strip()]
        proposals={}
        def add(start,end,source,label):
            original=(start,end)
            while True:
                prefix=_PREFIX.match(text[start:end])
                if not prefix:break
                start+=prefix.end()
            if start>=end or normalized(text[start:end]) in _GENERIC:
                return
            span=doc.char_span(start,end,alignment_mode="strict")
            if span is None:
                return
            item=proposals.setdefault((start,end),{"sources":set(),"labels":set(),"proposals":set(),"span":span})
            item["sources"].add(source);item["labels"].add(label);item["proposals"].add(original)
        for ent in doc.ents:add(ent.start_char,ent.end_char,"scispacy_broad",ent.label_)
        for ent in typed.ents:add(ent.start_char,ent.end_char,"scispacy_bc5cdr",ent.label_)
        if self.lexicon:
            for sentence in sentences:
                for start,end,_ in self.lexicon.find(sentence.text,sentence.start_char):add(start,end,"dictionary","ENTITY")
        ordered=sorted(proposals.items())
        spans=[]
        for (start,end),item in ordered:
            label="CHEMICAL" if "CHEMICAL" in item["labels"] else "DISEASE" if "DISEASE" in item["labels"] else "ENTITY"
            spans.append(Span(doc,item["span"].start,item["span"].end,label=label))
        doc.spans["kg_mentions"]=spans
        self.context(doc)
        abbreviations={(a.start_char,a.end_char):a._.long_form for a in doc._.abbreviations}
        result=[]
        for i,(((start,end),item),span) in enumerate(zip(ordered,spans)):
            sentence=next((s for s in sentences if s.start_char<=start and end<=s.end_char),None)
            if sentence is None:
                continue
            sid=sentences.index(sentence)
            longform=abbreviations.get((start,end))
            link_text=longform.text if longform is not None else text[start:end]
            alias_cuis=list(self.lexicon.aliases.get(normalized(link_text),())) if self.lexicon else []
            ontology_medication=bool(self.lexicon and set(alias_cuis)&self.lexicon.medication_cuis)
            flags={name:bool(getattr(span._,name)) for name in
                   ("is_negated","is_uncertain","is_historical","is_hypothetical","is_family")}
            modifiers=[]
            for modifier in span._.modifiers:
                a,b=modifier.modifier_span;cue=doc[a:b]
                modifiers.append({"text":cue.text,"start":cue.start_char,"end":cue.end_char,"category":modifier.category})
            eligible=ontology_medication or "CHEMICAL" in item["labels"]
            events=medication_events(text,start,end,sentence.start_char,sentence.end_char,eligible)
            record={"mention_id":f"{doc_id}:m{i}","text":text[start:end],"start":start,"end":end,"sentence_id":sid,
                    "sources":sorted(item["sources"]),"detector_labels":sorted(item["labels"]),
                    "original_proposal_spans":[list(p) for p in sorted(item["proposals"])],
                    "link_text":link_text,"alias_cui_candidates":alias_cuis,
                    "abbreviation_definition_span":[longform.start_char,longform.end_char] if longform is not None else None,
                    "context_flags":flags,"modifiers":modifiers,
                    "experiencer":"family_cue" if flags["is_family"] else "unresolved",
                    "sentence_time_expressions":time_expressions(sentence.text,sentence.start_char),
                    "medication_type_hint":{"ontology_ingredient_role":ontology_medication,"chemical_detector":"CHEMICAL" in item["labels"]},
                    "medication_event_candidates":events,"candidate_cuis":[],"linked_cui":None}
            assert record["text"]==text[record["start"]:record["end"]]
            result.append(record)
        return {"doc_id":doc_id,"text":text,"sentences":[{"sentence_id":i,"start":s.start_char,"end":s.end_char,"text":s.text}
                                                              for i,s in enumerate(sentences)],
                "mentions":result,"extractor":self.identity}
