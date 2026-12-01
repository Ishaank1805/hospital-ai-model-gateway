from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
from pathlib import Path
import json
ROOT=Path('/home/anivarth/college/sem5/TAH/project')
SRC=ROOT/'presentations/Topics_in_AI_for_Healthcare_Project_showcase_Nov20th_Event_Poster_Template.pptx'
OUT=ROOT/'presentations/draft/Hospital_Model_Router_First_Draft.pptx'
NS={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def el(tag,**kw): return E.Element('{'+NS[tag.split(':')[0]]+'}'+tag.split(':')[1],**{k:str(v) for k,v in kw.items()})
def sub(parent,tag,**kw):
 c=el(tag,**kw);parent.append(c);return c
with ZipFile(SRC) as z: files={n:z.read(n) for n in z.namelist()}
r=E.fromstring(files['ppt/slides/slide1.xml']); tree=r.find('p:cSld/p:spTree',NS)
shapes={int(s.find('p:nvSpPr/p:cNvPr',NS).get('id')):s for s in tree.findall('p:sp',NS)}
changes={
8:['Hospital Model Router'],
5:['Local hospital AI with selective cloud access to reduce patient-data exposure and API costs.'],
18:[
'Cloud-based clinical AI can expose sensitive patient records outside the hospital.',
'Patients need confidentiality. Clinicians need reliable AI support for hospital tasks.',
'Repeated cloud API calls add ongoing costs and dependence on external services.',
'Local capability varies. Redaction can miss identifiers, and pruning can remove important clinical facts.'
],
25:[
'A hospital gateway that decides which model answers and what patient data it may see.',
'For clinicians and hospital IT teams. Prefer local models when they can answer reliably.',
'Use cloud models selectively, with privacy checks and only the required evidence.',
'Built: local privacy protection, evidence selection and benchmarks. Full routing remains under development.'
],
33:[
'Separate privacy, evidence selection, retrieval and routing.',
'Compare redactors, selectors, retrieval and model pools.',
'Measure quality and leakage. Pruning can lose evidence.',
'Prefer local answers and restrict cloud use.'
],
11:[
'Clinician submits a question and record. The full design returns an answer, sources and disclosure details.',
'Python pipeline redacts note and question locally, then selects original sentences within a token budget.',
'Clinical Presidio protects identifiers. PubMedBERT and Laya select evidence. Empty evidence triggers abstention.',
'Planned routing weighs quality, cost and disclosure. Current code blocks cloud approval.'
],
87:[
'Benchmarked privacy, selection, retrieval and routing.',
'Clinical Presidio removed 93.8% of known identifier characters in 100 injected notes. Patterns matched the generator.',
'Tuned Laya saved 67.8% of tokens on 300 cases, but downstream QA did not improve.',
'Zero-shot Kev routing scored 54.3% versus 57.6% for one model. Textbook retrieval did not reliably help.',
'Next: train on model correctness. Validate clinically.'
],
60:[
'Clinicians could use AI while keeping more patient information inside the hospital.',
'Fewer cloud requests and smaller payloads could lower API spending. End-to-end savings are not yet measured.',
'Before deployment: clinical review, independent privacy testing, EHR integration and access controls.',
'Next: train on model-correctness labels, test specialists and compare with a fixed model per task.',
'Measure answer quality, residual leakage, cloud-call rate, tokens, latency and total cost together.'
],
44:['Course faculty, CDiTH and IIIT Hyderabad.','Open-source model and dataset contributors.'],
45:['Project update, 29 Oct 2026','Asclepius clinical-note dataset','Microsoft Presidio and pyDeid','PubMedBERT and Laya','MedRAG / MedCPT; MIRAGE'],
3:['Team member names: Ishaan Karan and Anivarth'],
52:[]}
# Replace text only, retaining every original shape, style, geometry and shared asset.
for id,lines in changes.items():
 s=shapes[id]; tx=s.find('p:txBody',NS); paras=tx.findall('a:p',NS)
 style=deepcopy(next((x for p in paras for x in p.findall('a:r/a:rPr',NS)),el('a:rPr',sz=2800)))
 # Use the template's body typeface and sizes. Remove instructional italics.
 if id not in (8,5,3):
  style.attrib.pop('i',None)
  style.attrib.pop('b',None)
  style.set('sz','2800')
 for p in paras: tx.remove(p)
 for i,line in enumerate(lines):
  p=sub(tx,'a:p'); pp=sub(p,'a:pPr')
  if id in (18,25,33,11,87,60):
   pp.set('marL','230000');pp.set('indent','-190000')
   sub(pp,'a:spcAft').append(el('a:spcPts',val=800))
   sub(pp,'a:buFont',typeface='Arial');sub(pp,'a:buChar',char='•')
  else: sub(pp,'a:buNone')
  rr=sub(p,'a:r');rr.append(deepcopy(style));sub(rr,'a:t').text=line
 if not lines: sub(tx,'a:p')
# Native, editable diagram in OUR APPROACH. Dashed outlines denote planned stages.
nextid=100
new=[]
def shape(x,y,w,h,text,size=24,fill=None,line=None,dashed=False,bold=False,align='ctr'):
 global nextid
 y=1138+(y-1138)*0.85 if y>=1138 and x<700 else y
 h=h*0.85 if y>=1138 and x<700 else h
 nextid+=1;s=el('p:sp');nv=sub(s,'p:nvSpPr');sub(nv,'p:cNvPr',id=nextid,name='Editable diagram '+str(nextid));sub(nv,'p:cNvSpPr',txBox=1);sub(nv,'p:nvPr')
 sp=sub(s,'p:spPr');xf=sub(sp,'a:xfrm');sub(xf,'a:off',x=round(x*12700),y=round(y*12700));sub(xf,'a:ext',cx=round(w*12700),cy=round(h*12700));sub(sp,'a:prstGeom',prst='rect').append(el('a:avLst'))
 if fill: sub(sp,'a:solidFill').append(el('a:srgbClr',val=fill))
 else: sub(sp,'a:noFill')
 ln=sub(sp,'a:ln',w=12700)
 if line:
  sub(ln,'a:solidFill').append(el('a:srgbClr',val=line))
  if dashed: sub(ln,'a:prstDash',val='dash')
 else: sub(ln,'a:noFill')
 tx=sub(s,'p:txBody');bp=sub(tx,'a:bodyPr',wrap='square',anchor='ctr',lIns=76200,rIns=76200,tIns=38100,bIns=38100);sub(bp,'a:noAutofit');sub(tx,'a:lstStyle')
 for txt in text.split('\n'):
  p=sub(tx,'a:p');pp=sub(p,'a:pPr',algn=align);sub(pp,'a:buNone');rr=sub(p,'a:r');rp=sub(rr,'a:rPr',sz=round(size*100),lang='en-US',b=int(bold));sub(rp,'a:solidFill').append(el('a:srgbClr',val='510604' if bold else '202020'));sub(rp,'a:latin',typeface='Aptos');sub(rr,'a:t').text=txt
 tree.append(s);new.append(dict(x=x,y=y,w=w,h=h,text=text,size=size,fill=fill,line=line,dashed=dashed,bold=bold,align=align));return nextid

def arrow(x1,y1,x2,y2):
 global nextid
 if x1<700: y1=1138+(y1-1138)*0.85; y2=1138+(y2-1138)*0.85
 nextid+=1;s=el('p:cxnSp');nv=sub(s,'p:nvCxnSpPr');sub(nv,'p:cNvPr',id=nextid,name='Workflow connector '+str(nextid));sub(nv,'p:cNvCxnSpPr');sub(nv,'p:nvPr');sp=sub(s,'p:spPr');xf=sub(sp,'a:xfrm')
 if x2<x1: xf.set('flipH','1')
 if y2<y1: xf.set('flipV','1')
 sub(xf,'a:off',x=round(min(x1,x2)*12700),y=round(min(y1,y2)*12700));sub(xf,'a:ext',cx=max(1,round(abs(x2-x1)*12700)),cy=max(1,round(abs(y2-y1)*12700)));sub(sp,'a:prstGeom',prst='line').append(el('a:avLst'));ln=sub(sp,'a:ln',w=19050);sub(ln,'a:solidFill').append(el('a:srgbClr',val='510604'));sub(ln,'a:tailEnd',type='triangle',w='sm',len='sm');tree.append(s);new.append(dict(arrow=[x1,y1,x2,y2]))
shape(59,1138,610,36,'FULL GATEWAY DESIGN',24,bold=True)
shape(112,1184,504,48,'Clinician question + EHR / image',24,'FFFFFF','510604')
arrow(364,1232,364,1250)
shape(112,1250,504,56,'Local intake + task classification\nRouting by quality, cost and disclosure',20,'FFFFFF','510604',True)
arrow(240,1306,203,1328);arrow(487,1306,517,1328)
shape(66,1328,274,58,'Local model / clinical tool\nRecord stays on-site',21,'E2EFD9','510604',True)
shape(373,1328,284,58,'Cloud policy gate\nBlock never-leave data',21,'FFFFFF','510604',True)
arrow(515,1386,515,1404)
shape(373,1404,284,69,'Clinical Presidio redaction\nPubMedBERT / Laya selection',20,'FFFFFF','510604')
arrow(515,1473,515,1488)
shape(373,1488,284,49,'Approved cloud model\nMinimal protected payload',18,'FFFFFF','510604',True)
arrow(203,1386,203,1552);arrow(515,1537,515,1552)
shape(66,1552,591,52,'Answer + sources + disclosure record\nOutput checks / abstain or ask clinician',19,'FFFFFF','510604',True)
shape(62,1610,602,37,'Dashed = planned. Current code blocks cloud approval.',20,align='left')
# Fill the existing central prototype area with editable example text.
shape(766,647,1003,38,'ILLUSTRATIVE PRIVACY AND EVIDENCE SELECTION',27,bold=True,align='left')
shape(766,691,475,130,'Clinical note\nPatient: Priya Nair. MRN: KMC-123458.\nNo fever. Takes warfarin 0.5 mg daily.\nBP 120/80 mmHg. Review in 7 days.',25,align='left')
shape(1284,691,485,130,'Protected evidence for a medication question\nTakes warfarin 0.5 mg daily.\nIdentifiers and unrelated sentences omitted.\nKeep the original clinical wording.',25,align='left')
arrow(1240,755,1277,755)
shape(766,836,1003,61,'Local models can retain the record in the full design. Cloud use requires a separate policy decision.\nThis example explains the intended payload, not a validated clinical result.',24,align='left')
# Notes carry exact source lineage and distinctions between current code and proposed design.
notes='''Draft sources: presentations/main (2).pdf, especially slides 1, 3, 8, 11-15 (updated 29 October); main (4)-1.pdf for initial baseline. Code inspected: hospital-ai-model-gateway/clinical_gateway/pipeline.py, privacy.py, selection.py and README.md. Current checked-out pipeline redacts note and question before selection, abstains on empty evidence and returns external_route_approved=False. The full local/cloud router, learned correctness policy, task classifier, output validation and disclosure audit are planned system components, not deployed features. Solid redaction/selection block represents implemented components; other diagram blocks are proposed integration. Privacy: 93.83% known PHI character removal on 100 synthetic-identifier-injected notes, silver profile-match labels, clinical recognizer patterns match generator formats; not exhaustive precision, independent privacy certification or real patient validation. Latest update: tuned Laya 67.76% tokens saved on 300 cases; downstream token F1 full note .529 vs tuned Laya .507. Kev pilot test n=5314: .543 vs best single .576, repeat-correctness evaluation. Retrieval: repaired-prompt Qwen3.5-4B primary BM25 delta -0.39 points, CI -1.50 to +0.72, not a reliable improvement. Current checkout's smaller three-case Laya pilot is separate and is not the source of the 300-case result. Main diagram adapted from latest update slide 11, with trained correctness routing proposed after the failure of zero-shot cards. Text example adapted from the synthetic note on slide 4; the chosen evidence is illustrative, not claimed as a recorded pipeline output. Team names from hospital-ai-model-gateway/presentations/hospital_ai_project_update/main.tex. Acknowledgment names inferred from course branding and previous update institute field, user may edit. Sources named in visible REFERENCES refer to technologies actually evaluated, not new external claims.'''
nr=el('p:notes');cs=sub(nr,'p:cSld');st=sub(cs,'p:spTree');nv=sub(st,'p:nvGrpSpPr');sub(nv,'p:cNvPr',id=1,name='');sub(nv,'p:cNvGrpSpPr');sub(nv,'p:nvPr');sub(st,'p:grpSpPr')
s=sub(st,'p:sp');nv=sub(s,'p:nvSpPr');sub(nv,'p:cNvPr',id=2,name='Notes');sub(nv,'p:cNvSpPr');sub(nv,'p:nvPr').append(el('p:ph',type='body',idx=1));sub(s,'p:spPr');tx=sub(s,'p:txBody');sub(tx,'a:bodyPr');sub(tx,'a:lstStyle');sub(sub(sub(tx,'a:p'),'a:r'),'a:t').text=notes
sub(nr,'p:clrMapOvr').append(el('a:masterClrMapping'))
files['ppt/notesSlides/notesSlide1.xml']=E.tostring(nr,xml_declaration=True,encoding='UTF-8',standalone=True)
REL='http://schemas.openxmlformats.org/package/2006/relationships';rels=E.Element('{'+REL+'}Relationships');E.SubElement(rels,'{'+REL+'}Relationship',Id='rId1',Type=NS['r']+'/slide',Target='../slides/slide1.xml');files['ppt/notesSlides/_rels/notesSlide1.xml.rels']=E.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)
rels=E.fromstring(files['ppt/slides/_rels/slide1.xml.rels']);E.SubElement(rels,'{'+REL+'}Relationship',Id='rIdNotesDraft',Type=NS['r']+'/notesSlide',Target='../notesSlides/notesSlide1.xml');files['ppt/slides/_rels/slide1.xml.rels']=E.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)
ct=E.fromstring(files['[Content_Types].xml']);E.SubElement(ct,'{http://schemas.openxmlformats.org/package/2006/content-types}Override',PartName='/ppt/notesSlides/notesSlide1.xml',ContentType='application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml');files['[Content_Types].xml']=E.tostring(ct,xml_declaration=True,encoding='UTF-8',standalone=True)
files['ppt/slides/slide1.xml']=E.tostring(r,xml_declaration=True,encoding='UTF-8',standalone=True)
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
 for name,b in files.items():z.writestr(name,b)
(ROOT/'.presentation-build/content.json').write_text(json.dumps({'changes':changes,'new':new},indent=2))
print(OUT)
