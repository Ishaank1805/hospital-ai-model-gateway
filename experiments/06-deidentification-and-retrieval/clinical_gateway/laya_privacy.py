"""Profile-free contextual PHI decisions over original candidate offsets."""
import math,re
from bisect import bisect_left, bisect_right
from functools import lru_cache
from .contracts import Span, PrivacyResult
from .selection import sentence_spans

TOKEN=re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\+?\d[\d ()-]{6,}\d|\w+(?:[.'’\-]\w+)*",re.UNICODE)
PHI_QUESTION={'type':'choice','instructions':'Classify only the candidate text as a private identifier in this clinical context. Clinical diagnoses, medications, doses, vital signs, ages and relative times are NONE.',
 'criteria':{'PERSON':'A patient, clinician, relative or other individual name.',
             'MRN':'A medical record number or patient identifying code.',
             'PHONE':'A personal telephone or fax number.',
             'LOCATION':'An identifying hospital ward, address or personal location.',
             'EMAIL':'A personal email address.',
             'NONE':'Not a private identifier: clinical information or ordinary text.'}}

def candidate_spans(text,max_words=4):
    if max_words<1:raise ValueError('max_words must be positive')
    spans=[]
    for sentence in sentence_spans(text):
        tokens=list(TOKEN.finditer(text,sentence.start,sentence.end))
        for i,token in enumerate(tokens):
            for n in range(1,min(max_words,len(tokens)-i)+1):
                spans.append(Span(token.start(),tokens[i+n-1].end()))
    return spans

@lru_cache(maxsize=2)
def _context_tokens(text):
    tokens=tuple((m.start(),m.end()) for m in TOKEN.finditer(text))
    return tokens,tuple(s for s,e in tokens),tuple(e for s,e in tokens)

def candidate_state(text,span):
    tokens,starts,ends=_context_tokens(text)
    left=bisect_right(ends,span.start)
    right=bisect_left(starts,span.end)
    return {'before':text[tokens[max(0,left-32)][0]:span.start] if left else '',
            'candidate':text[span.start:span.end],
            'after':text[span.end:tokens[min(len(tokens),right+32)-1][1]] if right<len(tokens) else ''}

class LayaPrivacy:
    name='laya'
    def __init__(self,model_path=None,agent=None,device='cpu',threshold=.5,batch_size=None,precision='fp32'):
        if not math.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('invalid threshold')
        if agent is None:
            if not model_path:raise ValueError('pinned model_path required')
            import laya
            agent=laya.load(str(model_path),device=device)
        self.agent=agent;self.threshold=threshold
        self.batch_size=(16 if device=='cuda' else 1) if batch_size is None else batch_size
        if type(self.batch_size) is not int or self.batch_size<1:raise ValueError('invalid batch size')
        self.require_cuda=device=='cuda'
        if precision not in ('fp32','fp16'):raise ValueError('invalid inference precision')
        self.precision=precision
        if self.require_cuda and precision=='fp32':
            # FP32 avoids shape-dependent FP16 probability shifts between batching modes.
            self.agent.amp_enabled=False
        if self.require_cuda and hasattr(agent,'device') and not str(agent.device).startswith('cuda'):
            raise RuntimeError('Laya failed to load on the requested CUDA device')
    def redact(self,text,profile=None):
        positives=[];candidates=candidate_spans(text);states=[]
        for span in candidates:
            state=candidate_state(text,span)
            if hasattr(self.agent,'tok'):
                from laya.common import build_sequence
                ids,_=build_sequence(self.agent.tok,state,self.agent._to_internal(PHI_QUESTION),
                        max_len=1000000,head_max_len=self.agent.cfg['head_max_len'])
                if len(ids)>self.agent.cfg['max_len']:raise ValueError('privacy candidate would truncate')
            states.append(state)
        if not states:predictions=[]
        elif self.batch_size>1 and hasattr(self.agent,'predict_batch'):
            predictions=self.agent.predict_batch(states,{'phi':PHI_QUESTION},batch_size=self.batch_size)
        else:predictions=[self.agent.predict(state,{'phi':PHI_QUESTION}) for state in states]
        if len(predictions)!=len(candidates):raise ValueError('missing Laya candidate decisions')
        if self.require_cuda and getattr(self.agent,'cpu_fallback_count',0):
            raise RuntimeError('GPU out of memory caused CPU fallback; refusing a GPU benchmark measurement')
        for span,prediction in zip(candidates,predictions):
            ans=prediction.get('answers',{}).get('phi',{})
            label=ans.get('choice')
            # Upstream choice confidence is entropy-based; use chosen-option probability.
            score=(ans.get('probabilities') or {}).get(label,ans.get('confidence'))
            if label not in PHI_QUESTION['criteria'] or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
                raise ValueError('invalid Laya privacy answer')
            if label!='NONE' and score>=self.threshold:
                positives.append((Span(span.start,span.end,label),float(score)))
        # Keep strongest overlapping candidate, preferring longer spans at equal confidence.
        selected=[]
        for span,score in sorted(positives,key=lambda pair:(-pair[1],-(pair[0].end-pair[0].start),pair[0].start)):
            if not any(span.start<s.end and s.start<span.end for s in selected):selected.append(span)
        selected.sort();chunks=[];start=0
        for s in selected:
            chunks.extend([text[start:s.start],f'[{s.label}]']);start=s.end
        chunks.append(text[start:])
        return PrivacyResult(''.join(chunks),selected,self.name,{'candidates':len(candidates),'threshold':self.threshold,'batch_size':self.batch_size,'precision':self.precision})
