import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from kg_selector.mention_grounding import AliasLexicon,ClinicalMentionExtractor,medication_events,time_expressions,match_grounded_sentences


@pytest.fixture(scope="module")
def extractor():
    # Actual CPU models, not a mocked span detector/context engine.
    return ClinicalMentionExtractor()


def mention(document,surface):
    return next(m for m in document["mentions"] if m["text"].casefold()==surface.casefold())


def test_negation_is_outside_link_span_and_scope_stops_at_conjunction(extractor):
    text="No evidence of pneumonia, but there is asthma."
    d=extractor(text,"negative")
    p=mention(d,"pneumonia");a=mention(d,"asthma")
    assert p["context_flags"]["is_negated"]
    assert not a["context_flags"]["is_negated"]
    assert p["link_text"]=="pneumonia" and text[p["start"]:p["end"]]==p["text"]
    assert all(not m["link_text"].lower().startswith(("no ","evidence of ")) for m in d["mentions"])


def test_family_and_uncertainty_are_separate_not_patient_facts(extractor):
    d=extractor("Family history of diabetes. The patient may have pneumonia.","context")
    assert mention(d,"diabetes")["context_flags"]["is_family"]
    assert mention(d,"diabetes")["experiencer"]=="family_cue"
    assert mention(d,"pneumonia")["context_flags"]["is_uncertain"]
    assert mention(d,"pneumonia")["experiencer"]=="unresolved"


def test_reported_stopping_and_proposed_restarting_not_conflated(extractor):
    text="Metformin was stopped on 2024-02-01. Consider restarting aspirin."
    d=extractor(text,"medications")
    stopped=mention(d,"metformin")["medication_event_candidates"][0]
    proposed=mention(d,"aspirin")["medication_event_candidates"][0]
    assert stopped["action"]=="stop" and stopped["factuality"]=="reported"
    assert stopped["event_time"]["normalized"]=="2024-02-01"
    t=stopped["event_time"];assert text[t["start"]:t["end"]]==t["text"]
    assert proposed["action"]=="resume" and proposed["factuality"]=="proposed_or_conditional"
    assert mention(d,"aspirin")["context_flags"]["is_hypothetical"]


def test_action_does_not_cross_test_noun_or_apply_to_wrong_drug(extractor):
    text="Creatinine testing was stopped. Warfarin was stopped; aspirin was continued."
    d=extractor(text,"scope")
    assert mention(d,"creatinine")["medication_event_candidates"]==[]
    assert mention(d,"warfarin")["medication_event_candidates"][0]["action"]=="stop"
    assert mention(d,"aspirin")["medication_event_candidates"][0]["action"]=="continue"


def test_negated_action_is_not_a_reported_discontinuation(extractor):
    d=extractor("Aspirin was not stopped.","negated-action")
    assert mention(d,"aspirin")["medication_event_candidates"][0]["factuality"]=="negated"


def test_negated_action_before_drug_is_not_a_positive_instruction(extractor):
    d=extractor("Do not stop aspirin.","negated-instruction")
    assert mention(d,"aspirin")["medication_event_candidates"][0]["factuality"]=="negated"


def test_instruction_is_not_past_administration(extractor):
    d=extractor("Stop aspirin.","instruction")
    assert mention(d,"aspirin")["medication_event_candidates"][0]["factuality"]=="instruction"


def test_calendar_month_does_not_become_modal_may():
    text="Aspirin was stopped in May 2024."
    events=medication_events(text,0,7,0,len(text),True)
    assert events[0]["factuality"]=="reported"
    assert events[0]["event_time"] is None


def test_times_preserve_literals_and_do_not_guess_ambiguous_dates():
    text="Since 2024-02-01, symptoms lasted four days. Invalid 2024-02-31."
    values=time_expressions(text,10)
    assert [v["normalized"] for v in values]==["2024-02-01",None,None]
    assert all(text[v["start"]-10:v["end"]-10]==v["text"] for v in values)


def test_dictionary_offsets_overlaps_and_ambiguous_names():
    lex=AliasLexicon({"C_A":[["A1","aspirin"]],"C_B":[["A2","MS"]],"C_C":[["A3","MS"]]})
    hits=list(lex.find("Aspirin was stopped. MS is ambiguous.",20))
    assert hits[0]==(20,27,("C_A",))
    assert any(cuis==("C_B","C_C") for _,_,cuis in hits)
    assert list(lex.find("ms was written in lowercase"))==[]


def test_original_text_and_candidate_offsets_always_round_trip(extractor):
    text="No pneumonia.\nAspirin was stopped after gastrointestinal bleeding."
    d=extractor(text,"offsets")
    assert d["text"]==text and len(d["sentences"])==2
    for m in d["mentions"]:
        assert m["text"]==text[m["start"]:m["end"]]
        for cue in m["modifiers"]:
            assert cue["text"]==text[cue["start"]:cue["end"]]
        assert m["linked_cui"] is None


def test_sentence_matching_uses_accepted_concepts_once_and_keeps_negative_evidence():
    sentence = {"sentence_id": 0, "start": 0, "end": 13, "text": "No pneumonia."}
    mention = {"sentence_id": 0, "linked_cui": "C1", "context_flags": {"is_negated": True}}
    unresolved = {"sentence_id": 0, "linked_cui": None, "candidate_cuis": [{"cui": "C2"}]}
    d = {"text": sentence["text"], "sentences": [sentence], "mentions": [mention, mention, unresolved]}
    matched = match_grounded_sentences(d, {"C1": .65, "C2": 1})
    assert matched[0]["text"] == "No pneumonia."
    assert matched[0]["score"] == .65 and matched[0]["matched_concepts"] == ["C1"]
    assert matched[0]["matched_mentions"][0]["context_flags"]["is_negated"]
    d["text"] = "X"
    with pytest.raises(ValueError, match="offsets"):
        match_grounded_sentences(d, {"C1": 1})
