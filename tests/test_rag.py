import math
from types import SimpleNamespace
from clinical_gateway.rag import merge_hits,format_context,format_options,parse_choice,mirage_sample,option_probs

def test_option_probs_renormalise_over_letters():
    lp={7:SimpleNamespace(logprob=math.log(.3)),8:SimpleNamespace(logprob=math.log(.1))}
    p=option_probs(lp,{'A':7,'B':8})
    assert abs(p['A']-.75)<1e-9 and abs(sum(p.values())-1)<1e-9

def test_merge_pools_corpora_by_score():
    a=[{'id':'a0','score':5.0},{'id':'a1','score':1.0}];b=[{'id':'b0','score':3.0}]
    assert [h['id'] for h in merge_hits([a,b],2)]==['a0','b0']

def test_medrag_formatting():
    assert format_options({'B':'no','A':'yes'})=='A. yes\nB. no'
    assert format_context([{'title':'T','content':'c'}])=='Document [0] (Title: T) c'

def test_parse_choice_handles_broken_json():
    assert parse_choice('{"step_by_step_thinking": "x", "answer_choice": "C"}')=='C'
    assert parse_choice('"answer_choice": B. Ceftriaxone')=='B'
    assert parse_choice('"answer_choice": Str(A)}')=='A'
    assert parse_choice('thinking...\n\nAnswer: C. Intubation.}')=='C'
    assert parse_choice('"answer_choice": "None of the above"')is None
    assert parse_choice('I think it is C')is None

def test_mirage_sample_is_deterministic_and_per_task():
    bench={'t1':{str(i):{'question':str(i)} for i in range(10)},'t2':{'x':{'question':'x'}}}
    rows=mirage_sample(bench,3)
    assert rows==mirage_sample(bench,3) and len(rows)==4 and rows[-1]['id']=='t2/x'
