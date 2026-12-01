"""Score runs/rf/*.jsonl and apply the pre-registered decision rule.
Usage: rag_reader_fix_report.py <dir> <tag>

Primary endpoint: equal-weight mean accuracy over MedQA, MedMCQA and MMLU-Med (6,545 questions). Truncated,
unparsed and invalid answers count as wrong. Contrasts for BM25 top 5, per question order ('' and '_s1'):
  D0 = bm25_k5_orig - cot_orig     the original retrieval penalty, same run
  D1 = bm25_k5_fix  - cot_fix      repaired retrieval vs matched repaired no-retrieval
  C  = bm25_k5_fix  - shuf_k5_fix  real passages vs a donor question's passages
  R  = D1 - 0.5*D0                 does the repair remove more than half the penalty
10,000 paired bootstrap samples, questions resampled within task, all conditions kept together; 95% percentile CIs.
POSITIVE (artifact rescue): in both orders U(D0)<0, L(D1)>-0.01 and L(R)>0.
GENUINE BENEFIT (the goal's positive result): L(D1)>0 and L(C)>0 in both orders, whether or not D0 shows a penalty.
CLEAR NEGATIVE: U(D1)<-0.01 in both orders (repaired retrieval still hurts).
NO BENEFIT (also a clear negative for "retrieval helps"): U(D1)<+0.01 in both orders, i.e. a gain of 1 point is ruled out.
Anything else is inconclusive. Rules fixed on 2026-10-25 before any Qwen3.5 result.
"""
import json,re,sys
from pathlib import Path
import numpy as np

TASKS=('medqa','medmcqa','pubmedqa','bioasq','mmlu');PRIMARY=('medqa','medmcqa','mmlu');REPS=10000;MARGIN=.01
REFUSAL=re.compile(r"(not (mentioned|provided|discussed|addressed|related|relevant|contain|directly)|do(es)? not (provide|mention|contain|discuss|address)|none of the (above|provided|documents|options)|cannot be determined|no (relevant|direct) information)",re.I)

def main():
    d=Path(sys.argv[1]);tag=sys.argv[2]
    runs={p.name[len(tag)+1:-6]:{r['id']:r for r in map(json.loads,open(p))} for p in sorted(d.glob(f'{tag}_*.jsonl'))}
    first=next(iter(runs.values()));ids={t:sorted(i for i,r in first.items() if r['task']==t) for t in TASKS}
    acc={c:{t:np.array([rs[i]['choice']==rs[i]['answer'] for i in ids[t]],dtype=float) for t in TASKS} for c,rs in runs.items()}
    print(f'{"condition":22s}'+''.join(f'{t:>9s}' for t in TASKS)+f'{"primary":>9s}{"avg5":>8s}{"unpars":>8s}{"trunc":>7s}{"refuse":>8s}')
    for c,rs in runs.items():
        n=len(rs);per=[acc[c][t].mean() for t in TASKS]
        print(f'{c:22s}'+''.join(f'{x:9.3f}' for x in per)+f'{np.mean([acc[c][t].mean() for t in PRIMARY]):9.3f}{np.mean(per):8.3f}'
              f'{sum(r["choice"] is None for r in rs.values())/n:8.3f}{sum(r["finish"]=="length" for r in rs.values())/n:7.3f}'
              f'{sum(bool(REFUSAL.search(r["output"])) for r in rs.values())/n:8.3f}')
    rng=np.random.default_rng(0);idx={t:rng.integers(0,len(ids[t]),(REPS,len(ids[t]))) for t in PRIMARY}
    def boot(c):return np.mean([acc[c][t][idx[t]].mean(1) for t in PRIMARY],0)  # same resamples for every condition
    def point(c):return np.mean([acc[c][t].mean() for t in PRIMARY])
    verdicts=[]
    for s in ('','_s1'):
        need=[f'{c}{s}' for c in ('cot_orig','bm25_k5_orig','cot_fix','bm25_k5_fix','shuf_k5_fix')]
        if not all(c in acc for c in need):print(f'\norder "{s or "_s0"}": missing {[c for c in need if c not in acc]}');continue
        co,bo,cf,bf,sf=need;B={c:boot(c) for c in need}
        con={'D0':(B[bo]-B[co],point(bo)-point(co)),'D1':(B[bf]-B[cf],point(bf)-point(cf)),'C':(B[bf]-B[sf],point(bf)-point(sf))}
        con['R']=(con['D1'][0]-.5*con['D0'][0],con['D1'][1]-.5*con['D0'][1])
        ci={k:(np.percentile(v,2.5),np.percentile(v,97.5)) for k,(v,_) in con.items()}
        print(f'\norder "{s or "_s0"}" (primary macro)')
        for k,(v,p) in con.items():print(f'  {k:3s} {p:+.4f}  95% CI [{ci[k][0]:+.4f}, {ci[k][1]:+.4f}]')
        verdicts.append({'rescue':ci['D0'][1]<0 and ci['D1'][0]>-MARGIN and ci['R'][0]>0,'benefit':ci['D1'][0]>0 and ci['C'][0]>0,
                         'negative':ci['D1'][1]<-MARGIN,'no_benefit':ci['D1'][1]<MARGIN})
    if len(verdicts)==2:
        v=('POSITIVE: genuine retrieval benefit' if all(x['benefit'] for x in verdicts) else 'CLEAR NEGATIVE: retrieval still hurts' if all(x['negative'] for x in verdicts)
           else 'CLEAR NEGATIVE: no benefit (>=1 pt gain ruled out)' if all(x['no_benefit'] for x in verdicts) else 'INCONCLUSIVE')
        if v.startswith('CLEAR NEGATIVE: no') and all(x['rescue'] for x in verdicts):v+='; the repair did remove the original penalty'
        print(f'\nVERDICT ({tag}, BM25 top 5): {v}')
    secondary=[c for c in ('bm25_k32_fix','medcpt_k5_fix','cot_con','bm25_k5_con') if c in acc]
    if secondary and 'cot_fix' in acc:
        print('\nsecondary vs cot_fix (primary macro, point and 95% CI)')
        for c in secondary:
            v=boot(c)-boot('cot_fix');print(f'  {c:16s} {point(c)-point("cot_fix"):+.4f}  [{np.percentile(v,2.5):+.4f}, {np.percentile(v,97.5):+.4f}]')
if __name__=='__main__':main()
