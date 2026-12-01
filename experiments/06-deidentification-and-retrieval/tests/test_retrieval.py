import tempfile
from pathlib import Path

import pytest

from clinical_gateway.retrieval_metrics import article_metrics, snippet_character_metrics
from clinical_gateway.retrieval_laya import evidence_state, rerank
from clinical_gateway.retrieval_state import QueryStore
from clinical_gateway.bioasq_data import official_questions, pubmed_id


def test_jsonl_preserves_unicode_separators_in_article_text(tmp_path):
    import json
    from clinical_gateway.reporting import read_jsonl
    records = [{'content': 'first\u2028second\u2029third\u0085fourth'}, {'id': '2'}]
    source = tmp_path / 'corpus.jsonl'
    source.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records))
    assert read_jsonl(source) == records


def test_article_metrics_hand_computed_and_capped_denominator():
    scores = article_metrics(['noise', 'a', 'b'], ['a', 'b'])
    assert scores['recall@10'] == 1
    assert scores['precision@10'] == .2
    assert scores['ap@10_capped'] == pytest.approx((.5 + 2 / 3) / 2)
    twelve_gold = article_metrics([str(i) for i in range(10)], [str(i) for i in range(12)])
    assert twelve_gold['ap@10_capped'] == 1
    assert twelve_gold['ap@10_all_gold'] == pytest.approx(10 / 12)
    assert twelve_gold['recall@100'] == pytest.approx(10 / 12)


def test_ranking_duplicates_and_pool_drift_are_rejected():
    with pytest.raises(ValueError):
        article_metrics(['a', 'a'], ['a'])
    with pytest.raises(ValueError):
        rerank([{'id': 'a'}], {'other': .9})
    assert rerank([{'id': 'a'}, {'id': 'b'}], {'a': .5, 'b': .5}) == ['a', 'b']


def test_snippet_union_does_not_double_count_or_cross_sections():
    gold = [('a', 'abstract', 0, 10), ('a', 'abstract', 5, 15)]
    predicted = [('a', 'abstract', 0, 5), ('a', 'title', 0, 5)]
    result = snippet_character_metrics(predicted, gold)
    assert result['precision'] == .5
    assert result['recall'] == pytest.approx(1 / 3)


def test_inference_state_has_no_gold_or_answers():
    assert evidence_state('question', 'passage') == {'question': 'question', 'passage': 'passage'}


def test_official_import_strips_gold_and_groups_duplicate_questions():
    payload = {'questions': [
        {'id': 'one', 'body': 'Question?', 'documents': ['http://www.ncbi.nlm.nih.gov/pubmed/123'],
         'exact_answer': 'SECRET', 'ideal_answer': ['SECRET'], 'snippets': [{'text': 'GOLD'}]},
        {'id': 'two', 'body': ' question? ', 'documents': ['123']}]}
    queries, gold = official_questions(payload)
    assert set(queries[0]) == {'id', 'body', 'split', 'question_group_sha256'}
    assert queries[0]['split'] == queries[1]['split']
    assert gold[0]['documents'] == ['123']
    assert gold[0]['snippets'] == [{'text': 'GOLD'}]
    assert pubmed_id('https://pubmed.ncbi.nlm.nih.gov/123/') == '123'
    with pytest.raises(ValueError):
        pubmed_id('not an article')


def test_resume_keeps_success_retries_errors_and_rejects_changed_identity():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'results.sqlite'
        first = QueryStore(path, {'model': 'original'}, ['1', '2'])
        first.save('1', {'ranking': ['a']})
        first.save('2', error='interrupted')
        resumed = QueryStore(path, {'model': 'original'}, ['1', '2'])
        assert resumed.read('1') == {'ranking': ['a']}
        resumed.save('2', {'ranking': ['b']})
        assert resumed.failures() == {}
        with pytest.raises(ValueError):
            resumed.save('1', {'ranking': ['different']})
        with pytest.raises(ValueError):
            QueryStore(path, {'model': 'changed'}, ['1', '2'])
