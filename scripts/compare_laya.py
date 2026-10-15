import argparse,json
from pathlib import Path
from clinical_gateway.laya_comparison import compare_reports
from clinical_gateway.reporting import write_report
p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--tuned',required=True);p.add_argument('--output',required=True)
a=p.parse_args();result=compare_reports(json.loads(Path(a.base).read_text()),json.loads(Path(a.tuned).read_text()))
write_report(a.output,result)
lines=['# Paired Laya comparison',f'Patients: {result["patients"]}','', '| Metric | Base | Fine-tuned | Difference |','|---|---:|---:|---:|']
for key,row in result['metrics'].items():lines.append(f'| {key} | {row["base"]:.5f} | {row["tuned"]:.5f} | {row["delta"]:+.5f} |')
lines.extend(['','Silver PHI labels do not support exhaustive precision/F1. Evidence overlap and lexical clinical-fact metrics do not establish clinical safety.'])
Path(a.output).with_suffix('.md').write_text('\n'.join(lines)+'\n')

# Add a predeclared common operating point without rerunning identical sentence scoring.
base=json.loads(Path(a.base).read_text());tuned=json.loads(Path(a.tuned).read_text())
if base['rows'] and 'selection' in base['rows'][0]:
    import copy
    from transformers import AutoTokenizer
    from clinical_gateway.reporting import read_jsonl
    from clinical_gateway.contracts import Span
    from clinical_gateway.selection import select_ranked
    from clinical_gateway.metrics import span_metrics
    from clinical_gateway.benchmark_selection import summarize
    tokenizer=AutoTokenizer.from_pretrained('.cache/qa_tokenizer',local_files_only=True)
    count=lambda text:len(tokenizer.encode(text,add_special_tokens=False))
    def rescore(report):
        report=copy.deepcopy(report)
        records={str(r['patient_id']):r for r in read_jsonl(report['manifest']['dataset'])}
        for row in report['rows']:
            if row['method']!='laya':continue
            r=records[str(row['patient_id'])];metadata=row['selection']['metadata']
            selected=select_ranked(r['note'],[Span(*s) for s in metadata['all_spans']],metadata['all_scores'],count,256,.4)
            row.update(span_metrics(selected.spans,[Span(*s) for s in r['gold_spans']],len(r['note'])))
            row.update(char_reduction_pct=100*(1-len(selected.text)/max(1,len(r['note']))),
                       token_reduction_pct=100*(1-selected.token_count/max(1,row['input_tokens'])),
                       selected_tokens=selected.token_count,empty=not bool(selected.text),budget_exceeded=selected.token_count>256)
        report['summary']=summarize(report['rows'])
        report['manifest']['settings']['threshold']=.4
        return report
    common=compare_reports(rescore(base),rescore(tuned))
    common.update(common_threshold=.4,source='cached identical per-sentence scores; original scoring latencies retained')
    write_report(Path(a.output).with_suffix('.common04.json'),common)
