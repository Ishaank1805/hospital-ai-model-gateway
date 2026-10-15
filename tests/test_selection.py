import math
import pytest

from clinical_gateway.selection import sentence_spans, select_ranked, LayaSelector, PubMedBertSelector


def count_words(text):
    return len(text.split())


def test_sentences_preserve_titles_decimals_negation_and_final_fragment():
    text = "Dr. Rao prescribed 0.5 mg. No fever. Follow up"
    assert [text[s.start:s.end] for s in sentence_spans(text)] == [
        "Dr. Rao prescribed 0.5 mg.", "No fever.", "Follow up"]


def test_budget_includes_separators_and_preserves_source_order():
    text = "No fever. Takes warfarin. Stable today."
    result = select_ranked(text, sentence_spans(text), [0.8, 0.9, 0.1], count_words, 4, 0.5)
    assert result.text == "No fever.\nTakes warfarin."
    assert result.token_count == 4
    assert result.spans[0].start == 0


def test_budget_never_keeps_oversized_sentence():
    text = "The patient has no fever."
    assert select_ranked(text, sentence_spans(text), [0.9], count_words, 2, 0.5).text == ""
    with pytest.raises(ValueError):
        select_ranked(text, sentence_spans(text), [math.nan], count_words, 9, 0.5)
    with pytest.raises(ValueError):
        select_ranked(text, sentence_spans(text), [0.9], count_words, 0, 0.5)


def test_pubmedbert_refuses_missing_trained_weights(tmp_path):
    (tmp_path / "config.json").write_text('{}')
    with pytest.raises(FileNotFoundError, match="trained"):
        PubMedBertSelector(tmp_path, count_words)


def test_pubmedbert_refuses_encoder_only_checkpoint(tmp_path):
    import torch
    from safetensors.torch import save_file
    save_file({"bert.embeddings.word_embeddings.weight": torch.zeros(2, 3)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="classifier"):
        PubMedBertSelector(tmp_path, count_words)


class TinyTokenizer:
    mask_token = "[MASK]"
    mask_token_id = 3
    cls_token_id = 1
    sep_token_id = 2

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = list(range(len(text.split())))
        return {"input_ids": ids[:max_length] if truncation and max_length is not None else ids}


class TruncatingAgent:
    cfg = {"max_len": 64, "head_max_len": 192}
    tok = TinyTokenizer()

    def _to_internal(self, question):
        return {"t": "noul", "ins": question["instructions"], "crit": question["criteria"]}

    def predict(self, state, questions):
        raise AssertionError("Model must not run on overflowing input")


def test_injected_laya_agent_uses_actual_sdk_limit():
    selector = LayaSelector(count_words, agent=TruncatingAgent(), max_len=1024)
    with pytest.raises(ValueError, match="truncate"):
        selector.select(" ".join(["word"] * 100), "What happened?", "Question Answering", 256)


class MissingAnswerAgent:
    def predict(self, state, questions):
        return {"answers": {}}


def test_missing_laya_answer_fails_instead_of_dropping_evidence():
    selector = LayaSelector(count_words, agent=MissingAnswerAgent())
    with pytest.raises(ValueError, match="answer"):
        selector.select("No fever.", "Is there fever?", "Question Answering", 10)


def test_empty_note_does_not_call_model():
    selector = LayaSelector(count_words, agent=MissingAnswerAgent())
    assert selector.select("", "What happened?", "Question Answering", 10).text == ""
