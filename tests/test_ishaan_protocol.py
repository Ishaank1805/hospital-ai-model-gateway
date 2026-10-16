from baselines.ishaan_downstream_metrics import compute_qa_metrics,check_privacy_leakage_llm,build_prompt
from clinical_gateway.benchmark_qa import utility_metrics
from clinical_gateway.laya_downstream import messages_for

def test_archive_metric_is_distinct_from_standard_token_f1():
    assert compute_qa_metrics('aspirin aspirin','aspirin aspirin')['token_f1']==.5
    assert utility_metrics('aspirin aspirin','aspirin aspirin')['token_f1']==1

def test_original_qa_prompt_is_used_verbatim():
    question='Which medication?';context='Takes aspirin.'
    assert messages_for({'question':question},'minimization',context)[1]['content']==build_prompt(context,question)

def test_offline_original_leakage_matches_phone_digits_and_surname(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY','unused-test-key')
    leaked,details=check_privacy_leakage_llm('Smith can be called at 2125550199.',{'patient_name':'John Smith','phone':'212-555-0199'})
    assert leaked
    assert any(item.startswith('patient_surname:') for item in details)
    assert any(item.startswith('phone:') for item in details)
