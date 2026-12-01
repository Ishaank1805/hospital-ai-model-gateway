"""Pretrained Laya evidence reranking, bounded windows and exact pool preservation."""
import math

RELEVANCE = {'type': 'noul',
    'instructions': 'Does this passage provide biomedical evidence useful for answering the question? Evidence addressing part of the question counts; a merely related topic does not.',
    'criteria': {'true': 'Contains specific evidence useful for answering at least part of the question.',
                 'false': 'Unrelated, or mentions the topic without evidence that helps answer the question.'}}


def evidence_state(question, passage):
    return {'question': question, 'passage': passage}


def rerank(candidates, article_scores):
    ids = [r['id'] for r in candidates]
    if len(set(ids)) != len(ids) or set(article_scores) != set(ids):
        raise ValueError('candidate pool mismatch')
    if any(not isinstance(s, (float, int)) or not math.isfinite(s) or not 0 <= s <= 1 for s in article_scores.values()):
        raise ValueError('invalid Laya relevance probability')
    return sorted(ids, key=lambda identifier: (-article_scores[identifier], ids.index(identifier)))


class LayaReranker:
    def __init__(self, path, batch_size=16):
        import laya
        self.agent = laya.load(str(path), device='cuda')
        if not str(self.agent.device).startswith('cuda'):
            raise RuntimeError('Laya must run on CUDA')
        self.agent.amp_enabled = False
        self.batch_size = batch_size

    def score(self, question, articles):
        from laya.common import build_sequence
        states = []; ownership = []; windows = []
        for article in articles:
            text = article['content']
            offsets = self.agent.tok(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
            if not offsets:
                raise ValueError('article has no tokens')
            start_token = 0
            while start_token < len(offsets):
                end_token = min(start_token + 256, len(offsets))
                while True:
                    start = offsets[start_token][0]; end = offsets[end_token - 1][1]
                    state = evidence_state(question, text[start:end])
                    ids, _ = build_sequence(self.agent.tok, state, self.agent._to_internal(RELEVANCE),
                                            max_len=1000000, head_max_len=self.agent.cfg['head_max_len'])
                    if len(ids) <= self.agent.cfg['max_len']:
                        break
                    if end_token - start_token <= 1:
                        raise ValueError('question and one passage token exceed Laya context')
                    end_token = start_token + (end_token - start_token) // 2
                states.append(state); ownership.append(article['id'])
                windows.append({'article_id': article['id'], 'section': article.get('section', 'passage'),
                                'start': start, 'end': end, 'input_tokens': len(ids)})
                if end_token == len(offsets):
                    break
                start_token = max(start_token + 1, end_token - 32)
        predictions = self.agent.predict_batch(states, {'relevant': RELEVANCE}, batch_size=self.batch_size)
        if len(predictions) != len(states) or getattr(self.agent, 'cpu_fallback_count', 0):
            raise RuntimeError('missing predictions or CUDA fallback')
        scores = {r['id']: 0.0 for r in articles}
        for article_id, window, prediction in zip(ownership, windows, predictions):
            score = prediction.get('answers', {}).get('relevant', {}).get('noul')
            if not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('invalid relevance probability')
            scores[article_id] = max(scores[article_id], float(score))
            window['score'] = float(score)
        return scores, windows
