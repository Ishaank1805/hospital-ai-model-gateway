from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
from PIL import ImageFont
root=Path('/home/anivarth/college/sem5/TAH/project');src=root/'presentations/draft/Hospital_Model_Router_Refined_Layout.pptx';dst=root/'presentations/draft/Hospital_Model_Router_Latest_Findings.pptx'
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
def q(t):return '{'+ns[t.split(':')[0]]+'}'+t.split(':')[1]
def sub(p,t,**kw):return E.SubElement(p,q(t),**{k:str(v) for k,v in kw.items()})
with ZipFile(src) as z:parts={i.filename:(i,z.read(i.filename)) for i in z.infolist()}
r=E.fromstring(parts['ppt/slides/slide1.xml'][1]);tree=r.find('p:cSld/p:spTree',ns);sh={int(s.find('p:nvSpPr/p:cNvPr',ns).get('id')):s for s in tree.findall('p:sp',ns)}
def set_paragraphs(ident,lines,size=None,leading=None,gap=None):
 body=sh[ident].find('p:txBody',ns);template=deepcopy(body.find('a:p',ns))
 for p in body.findall('a:p',ns):body.remove(p)
 for text in lines:
  p=deepcopy(template);texts=p.findall('.//a:t',ns);texts[0].text=text
  for t in texts[1:]:t.text=''
  if size:
   for rp in p.findall('.//a:rPr',ns):rp.set('sz',str(round(size*100)))
  pp=p.find('a:pPr',ns)
  if gap is not None:
   for old in pp.findall('a:spcAft',ns):pp.remove(old)
   sub(sub(pp,'a:spcAft'),'a:spcPts',val=round(gap*100))
  if leading:
   for old in pp.findall('a:lnSpc',ns):pp.remove(old)
   sub(sub(pp,'a:lnSpc'),'a:spcPts',val=round(leading*100))
  body.append(p)
old=[''.join(p.xpath('.//a:t/text()',namespaces=ns)) for p in sh[33].findall('p:txBody/a:p',ns)]
old[1]=old[1].replace('and Laya redaction','and fine-tuned Laya redaction')
old[2]=old[2].replace('Laya reranking did not improve','Pretrained and fine-tuned Laya did not improve')
old[4]='We next tested how model size changes the context needed for an answer. Stronger readers often needed more of the record. Separately, our mention/graph selector retained linked facts and met its aggregate quality target with 30.26% context reduction.'
set_paragraphs(33,old)
set_paragraphs(87,[
'Fine-tuned Laya improved evidence selection, but not final QA.',
'MedRAG/Jev-RAG did not reliably help, even with fine-tuned Laya.',
'Zero-shot Jev/Kev scored 54.3% versus 57.6% on MediPhi; MedQA tied at 80.5%. Router training should use actual outputs.',
'Stronger readers often needed more context. No lower-disclosure option was certified; local Llama-3B with full notes averaged only 0.6 F1 points behind the 32B reference.',
'Mention selection cut 30.26% of context with a 1.34-point F1 loss on synthetic records. A simpler lexical/section control performed similarly.'
],gap=4)
# References cover actual experiment resources. Detailed sources and scope remain in notes.
set_paragraphs(45,[
'Asclepius / PMC-Patients; PubMed / BioASQ;',
'MedQA; MedMCQA; PubMedQA; MMLU-Med;',
'MIRAGE; MedMentions; LLMRouterBench;',
'MedRAG Textbooks; StatPearls; UMLS/SNOMED CT;',
'Presidio; pyDeid; PubMedBERT; Laya; Jev/Kev;',
'MedRAG; MedCPT; SapBERT; FAISS;',
'scispaCy / BC5CDR; medspaCy; spaCy;',
'Qwen2.5/3.5; Llama3.1/3.2; MediPhi;',
'Gemini (hybrid labels); gpt-oss (reference pilot);',
'"Stronger Models Need More of the Record".'
],size=20,leading=20.5,gap=0)
# Separate model/disclosure evaluation from mention-based record compaction.
gf=tree.find('p:graphicFrame',ns);tbl=gf.find('a:graphic/a:graphicData/a:tbl',ns);rows=tbl.findall('a:tr',ns)
def set_cell(cell,text):
 body=cell.find('a:txBody',ns);p=deepcopy(body.find('a:p',ns))
 for old in body.findall('a:p',ns):body.remove(old)
 texts=p.findall('.//a:t',ns);texts[0].text=text
 for t in texts[1:]:t.text=''
 body.append(p)
for row in rows:
 cells=row.findall('a:tc',ns);area=''.join(cells[0].xpath('.//a:t/text()',namespaces=ns))
 if area=='RAG':set_cell(cells[1],'MedRAG / Jev-RAG, BM25, MedCPT, FAISS; fine-tuned Laya')
 if area=='EMR':
  set_cell(cells[0],'Record cut');set_cell(cells[1],'scispaCy/medspaCy, SapBERT/graphs; mentions, 2,000-record tests, ablations')
  extra=deepcopy(row);ec=extra.findall('a:tc',ns);set_cell(ec[0],'Model size');set_cell(ec[1],'Qwen/Llama context needs; calibrated menus, certification, shift tests');tbl.insert(list(tbl).index(row),extra)
font=ImageFont.truetype(str(root/'.presentation-build/Calibri.ttf'),80);cols=tbl.findall('a:tblGrid/a:gridCol',ns);width=int(cols[1].get('w'))/12700-8;heights=[]
for row in tbl.findall('a:tr',ns):
 text=' '.join(row.findall('a:tc',ns)[1].xpath('.//a:t/text()',namespaces=ns));count=1;line=''
 for word in text.split():
  candidate=(line+' '+word).strip()
  if line and font.getlength(candidate)/4>width:count+=1;line=word
  else:line=candidate
 h=count*22+6;heights.append(h);row.set('h',str(h*12700))
gf.find('p:xfrm/a:ext',ns).set('cy',str(sum(heights)*12700))
next_top=566+sum(heights)+18
sh[251].find('p:spPr/a:xfrm/a:off',ns).set('y',str(next_top*12700));sh[60].find('p:spPr/a:xfrm/a:off',ns).set('y',str((next_top+46)*12700));sh[60].find('p:spPr/a:xfrm/a:ext',ns).set('cy',str((1147-next_top-46)*12700))
# Preserve the next-step intent while allowing room for both experimental rows.
set_paragraphs(60,['Train routing on repeated outputs and calibrate disclosure limits.','Integrate multimodal specialists for clinical text and medical images.','Validate with clinicians and hospital records.'])
# Append source details and reference scope without replacing the existing experiment reports.
note_key='ppt/notesSlides/notesSlide1.xml';note=E.fromstring(parts[note_key][1]);body=note.find('p:cSld/p:spTree/p:sp/p:txBody',ns)
extra_notes='''Update: visible findings now include the nine-reader context/disclosure study (Ishaan 12c11da) and conservative mention-based compaction (Vikesh d3a7f73), as distinct experiments. The former could not certify any lower-disclosure candidate and fell back to the full-note 32B reference. Local Llama-3B lost 0.006 F1 on average; its 95% interval is -0.005 to +0.017 in reference-minus-local loss, so this is a point comparison, not a universal clinical guarantee. The latter independently confirmed 30.26% reduction and 1.34-point mean F1 loss, CI 0.87-1.83, on 2,000 new synthetic notes; subgroup results differ and the CUI-free lexical/section control was statistically similar. These studies have different readers, cohorts and decision criteria.\n\nFine-tuning: Laya evidence selection, Laya PHI span classification and Laya passage usefulness were separate training experiments. The BioASQ-derived reranking comparison used original pretrained Laya. The MIRAGE usefulness comparison used fine-tuned Laya. Kev-9B routing was zero-shot in the committed study; project-specific Kev retrieval fine-tuning is not asserted here.\n\nReferences inventory: Asclepius Synthetic Clinical Notes, Kweon et al., based on PMC-Patients; MIRAGE medical benchmark and its MedQA, MedMCQA, PubMedQA, BioASQ-Y/N and MMLU-Med subsets; public rag-mini-bioasq corpus derived from PubMed abstracts, not a full-PubMed or official full BioASQ evaluation; MedMentions annotated UMLS mentions; LLMRouterBench MedQA subset; MedRAG Textbooks and StatPearls MedText corpora; UMLS and SNOMED CT concept/graph artifacts; Microsoft Presidio; GEMINI-Medicine pyDeid; PubMedBERT; Laya and Laya-Finetune/RLCD; Jev System One approach and Kev-9B zero-shot model-card pilot; MedRAG; NCBI MedCPT; FAISS; SapBERT; scispaCy broad/BC5CDR models; medspaCy; spaCy; Qwen2.5 readers and Qwen3.5 extraction/reader follow-ups; Llama3.2 1B/3B and Llama3.1 8B; five MediPhi specialists and merged MediPhi-Instruct; Gemini-assisted hybrid evidence labels; gpt-oss reference pilot through Groq, replaced by local reference per protocol; original Qwen2.5-32B AWQ reference; Stronger Models Need More of the Record, supplied ACL draft. Core reproducibility stack includes PyTorch, Hugging Face Transformers/tokenizers, vLLM, AutoAWQ, scikit-learn, SciPy, NumPy, pandas, pytest, SLURM; BM25 uses Anserini/Pyserini. These engineering dependencies are listed here rather than crowding the visible reference area. Planned-only evaluation sets are not presented as completed experiments.\n\nPrimary committed sources: https://github.com/Ishaank1805/hospital-ai-model-gateway/commit/12c11da9b9164e9f03c99414c3135b0f1e4192d5 and https://github.com/Ishaank1805/hospital-ai-model-gateway/commit/d3a7f73f5f54f953adcd140fd6fcdc110c4b2a9a . Supplied paper: presentations/stronger_models_need_more_acl.pdf, especially Sections 4-7.'''
p=sub(body,'a:p');run=sub(p,'a:r');sub(run,'a:t').text=extra_notes
parts[note_key]=(parts[note_key][0],E.tostring(note,xml_declaration=True,encoding='UTF-8',standalone=True))
parts['ppt/slides/slide1.xml']=(parts['ppt/slides/slide1.xml'][0],E.tostring(r,xml_declaration=True,encoding='UTF-8',standalone=True))
with ZipFile(dst,'w',ZIP_DEFLATED) as z:
 for info,data in parts.values():z.writestr(info,data)
print(dst);print('Experiment rows:',len(heights)-1,'Table height:',sum(heights))
