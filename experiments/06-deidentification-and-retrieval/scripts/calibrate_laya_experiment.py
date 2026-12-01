"""Calibrate an evidence threshold from held-out validation sentence scores."""
import argparse,json,statistics
from pathlib import Path
from transformers import AutoTokenizer
from clinical_gateway.contracts import Span
from clinical_gateway.metrics import span_metrics
from clinical_gateway.reporting import read_jsonl,write_report
from clinical_gateway.selection import select_ranked

def main():
    p=argparse.ArgumentParser();p.add_argument('--scores',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    run=json.loads(Path(a.scores).read_text())
    if not run.get('complete'):raise ValueError('incomplete calibration run')
    dataset=run['manifest']['dataset']
    if Path(dataset).name not in ('selector_val.jsonl','calibration_notes.jsonl'):raise ValueError('validation/calibration data required')
    records={str(r['patient_id']):r for r in read_jsonl(dataset)}
    tok=AutoTokenizer.from_pretrained('.cache/qa_tokenizer',local_files_only=True)
    trials=[]
    for threshold in (.1,.2,.3,.4,.5,.6,.7,.8,.9):
        metrics=[]
        for row in run['rows']:
            if row['method']!='laya':continue
            r=records[str(row['patient_id'])];m=row['selection']['metadata']
            result=select_ranked(r['note'],[Span(*s) for s in m['all_spans']],m['all_scores'],
                lambda text:len(tok.encode(text,add_special_tokens=False)),256,threshold)
            metrics.append(span_metrics(result.spans,[Span(*s) for s in r['gold_spans']],len(r['note'])))
        trials.append({'threshold':threshold,'f1':statistics.mean(m['f1'] for m in metrics),
                       'recall':statistics.mean(m['recall'] for m in metrics),'patients':len(metrics)})
    eligible=[t for t in trials if t['recall']>=.75] or trials
    chosen=max(eligible,key=lambda t:(t['f1'],t['threshold']))
    write_report(a.output,{'selected_threshold':chosen['threshold'],'chosen':chosen,'trials':trials,'validation_manifest':run['manifest']})
if __name__=='__main__':main()
