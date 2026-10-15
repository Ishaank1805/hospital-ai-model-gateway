"""Matched cached transformations for local downstream generation."""
from .benchmark_qa import section_context

def messages_for(record,mode,context):
    if mode=='minimization':
        from baselines.ishaan_downstream_metrics import build_prompt
        return [{'role':'system','content':'You are a precise clinical documentation assistant. Answer the question based strictly on the provided documentation. Keep the answer concise and accurate.'},
                {'role':'user','content':build_prompt(context,record['question'])}]
    return [{'role':'system','content':'You are a clinical decision support assistant. Provide an accurate, concise factual summary based strictly on the provided clinical note. Do not invent facts.'},
            {'role':'user','content':f'Clinical Note:\n{context}\n\nTask: {record.get("question", "Summarize the clinical note.")}'}]

def contexts_for(record,mode,base,tuned):
    pid=str(record['patient_id'])
    if pid not in base or pid not in tuned:raise ValueError('missing paired predictions')
    key='selection' if mode=='minimization' else 'redaction'
    note=record['note'] if mode=='minimization' else record.get('llm_injected_note',record.get('note',''))
    contexts={'full_note':(note,0),'base_laya':(base[pid][key]['text'],base[pid]['latency_ms']),
              'tuned_laya':(tuned[pid][key]['text'],tuned[pid]['latency_ms'])}
    if mode=='minimization':contexts['section_minimizer']=(section_context(note),0)
    else:
        from baselines.entity_redactor import redact_sensitive_entities
        import time
        begin=time.perf_counter()
        # Original baseline is profile-assisted; keep that advantage explicit in the name.
        result=redact_sensitive_entities(note,record.get('synthetic_profile',{}))
        contexts['original_profile_assisted']=(result[0] if isinstance(result,tuple) else result,(time.perf_counter()-begin)*1000)
    return contexts
