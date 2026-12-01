import ast,json,hashlib,sys
from pathlib import Path
sys.path.insert(0,'scripts')
import kg_eval as E
from kg_selector.mention_selection import select
from transformers import AutoTokenizer
run=Path('reports/kg/20261110-mention-v3')
original=json.loads((run/'frozen.json').read_text())
unchanged=[]
for name in ('kg_selector/mention_selection.py','kg_selector/selection.py','kg_selector/refinement.py','kg_selector/models.json','ported/ishaan_12c11da/scripts/selqa_common.py'):
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==original['sources'][name],name
 unchanged.append(name)
def definition(path,name):
 tree=ast.parse(path.read_text())
 if '.' in name:
  cls,method=name.split('.');node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
  node=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==method)
 else:node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 return ast.dump(node,include_attributes=False)
functions={'kg_selector/runtime.py':['Generator.generate','ConceptIndex.encode','ConceptIndex.search','ConceptIndex.neighbors'],
           'kg_selector/mention_grounding.py':['ClinicalMentionExtractor.__call__','AliasLexicon.find','AliasLexicon.__init__']}
for name,names in functions.items():
 for func in names:assert definition(Path(name),func)==definition(run/'source'/name,func),(name,func)
data={r['patient_id']:r for r in E.read(Path('data/kg_mention_confirmation.jsonl'))}
features={r['patient_id']:r['features'] for r in E.read(run/'features-confirmation.jsonl')}
contexts=E.read(run/'contexts-confirmation.jsonl')
pins=json.loads(Path('kg_selector/models.json').read_text())['reader']
tok=AutoTokenizer.from_pretrained(pins['model'],revision=pins['revision'])
count=lambda text:len(tok.encode(text,add_special_tokens=False))
checked=0
for row in contexts:
 method=row['method']
 if method not in ('conservative65','no_graph','lexical_only'):continue
 r=data[row['patient_id']]
 result=select(r['note'],r['question'],features[r['patient_id']],count,'conservative65',
               use_graph=method!='no_graph',lexical_only=method=='lexical_only')
 assert result['context']==row['context'] and result['spans']==row['spans'],(row['patient_id'],method)
 checked+=1
result={'checked_contexts':checked,'matches_frozen_saved_contexts':True,'unchanged_prediction_files':unchanged,
        'unchanged_function_ast':functions,
        'scope':'Cached-feature CPU regression; not a new NER, embedding or answer-generation evaluation',
        'review_changes':'Stricter artifact/GPU preconditions; contracted-negation metadata; extra structured date attributes; no scoring or reader generation change'}
with Path('reports/kg/review/context-parity.json').open('x') as out:json.dump(result,out,indent=2)
print(json.dumps(result,indent=2))
