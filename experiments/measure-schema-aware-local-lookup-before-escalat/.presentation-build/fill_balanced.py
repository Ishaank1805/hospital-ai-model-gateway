from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from copy import deepcopy
from pathlib import Path
import json
ROOT=Path('/home/anivarth/college/sem5/TAH/project')
SRC=ROOT/'presentations/Topics_in_AI_for_Healthcare_Project_showcase_Nov20th_Event_Poster_Template.pptx'
OUT=ROOT/'presentations/draft/Hospital_Model_Router_Balanced_Final.pptx'
NS={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def el(tag,**kw): return E.Element('{'+NS[tag.split(':')[0]]+'}'+tag.split(':')[1],**{k:str(v) for k,v in kw.items()})
def sub(parent,tag,**kw):
 c=el(tag,**kw);parent.append(c);return c
with ZipFile(SRC) as z: files={n:z.read(n) for n in z.namelist()}
r=E.fromstring(files['ppt/slides/slide1.xml']); tree=r.find('p:cSld/p:spTree',NS)
shapes={int(s.find('p:nvSpPr/p:cNvPr',NS).get('id')):s for s in tree.findall('p:sp',NS)}
changes={int(k):v for k,v in json.loads((ROOT/'.presentation-build/balanced_content.json').read_text()).items()}
# Replace text only, retaining every original shape, style, geometry and shared asset.
for id,lines in changes.items():
 s=shapes[id]; tx=s.find('p:txBody',NS); paras=tx.findall('a:p',NS)
 style=deepcopy(next((x for p in paras for x in p.findall('a:r/a:rPr',NS)),el('a:rPr',sz=2800)))
 # Use the template's body typeface and sizes. Remove instructional italics.
 if id not in (8,5,3):
  style.attrib.pop('i',None)
  style.attrib.pop('b',None)
  style.set('sz', '2600' if id in (33,11,87) else '2800')
 for p in paras: tx.remove(p)
 for i,line in enumerate(lines):
  p=sub(tx,'a:p'); pp=sub(p,'a:pPr')
  if id in (18,25,11,87,60):
   pp.set('marL','230000');pp.set('indent','-190000');sub(pp,'a:buFont',typeface='Arial');sub(pp,'a:buChar',char='•')
  else: sub(pp,'a:buNone')
  if id in (18,25,33,11,87,60): sub(pp,'a:spcAft').append(el('a:spcPts',val=600 if id in (18,25,11,87,60) else 1100))
  rr=sub(p,'a:r');rr.append(deepcopy(style));sub(rr,'a:t').text=line
 if not lines: sub(tx,'a:p')
# Native, editable diagram in OUR APPROACH. Dashed outlines denote planned stages.
nextid=100
new=[]
def shape(x,y,w,h,text,size=24,fill=None,line=None,dashed=False,bold=False,align='ctr'):
 global nextid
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
  p=sub(tx,'a:p');pp=sub(p,'a:pPr',algn=align);sub(pp,'a:buNone');rr=sub(p,'a:r');rp=sub(rr,'a:rPr',sz=round(size*100),lang='en-US',b=int(bold));sub(rp,'a:solidFill').append(el('a:srgbClr',val='510604' if bold else '202020'));sub(rp,'a:latin',typeface='Calibri');sub(rr,'a:t').text=txt
 tree.append(s);new.append(dict(x=x,y=y,w=w,h=h,text=text,size=size,fill=fill,line=line,dashed=dashed,bold=bold,align=align));return nextid

def arrow(x1,y1,x2,y2):
 global nextid
 nextid+=1;s=el('p:cxnSp');nv=sub(s,'p:nvCxnSpPr');sub(nv,'p:cNvPr',id=nextid,name='Workflow connector '+str(nextid));sub(nv,'p:cNvCxnSpPr');sub(nv,'p:nvPr');sp=sub(s,'p:spPr');xf=sub(sp,'a:xfrm')
 if x2<x1: xf.set('flipH','1')
 if y2<y1: xf.set('flipV','1')
 sub(xf,'a:off',x=round(min(x1,x2)*12700),y=round(min(y1,y2)*12700));sub(xf,'a:ext',cx=max(1,round(abs(x2-x1)*12700)),cy=max(1,round(abs(y2-y1)*12700)));sub(sp,'a:prstGeom',prst='line').append(el('a:avLst'));ln=sub(sp,'a:ln',w=19050);sub(ln,'a:solidFill').append(el('a:srgbClr',val='510604'));sub(ln,'a:tailEnd',type='triangle',w='sm',len='sm');tree.append(s);new.append(dict(arrow=[x1,y1,x2,y2]))
# Central editable architecture. Orthogonal connectors run only through clear gutters.
shape(765,541,1000,36,'PROPOSED HOSPITAL GATEWAY',27,bold=True,align='left')
shape(765,595,210,106,'CLINICAL INTAKE\nQuestion + task\nProse / structured EMR',21,'FFFFFF','510604')
shape(1005,595,230,106,'LOCAL PRIVACY\nClinical Presidio\npyDeid / PHI detection',22,'FFFFFF','510604')
shape(1265,595,230,106,'EVIDENCE SELECTION\nPubMedBERT / Laya\nMention + graph / scope',21,'E2EFD9','510604')
shape(1525,595,240,106,'ROUTING POLICIES\nJev / Kev model cards\nCalibrated disclosure menu',21,'FFFFFF','510604')
arrow(975,648,1005,648);arrow(1235,648,1265,648);arrow(1495,648,1525,648)
# One branch backbone, with arrowheads only at destination boxes.
arrow(1645,701,1645,729)
# Add line segments without arrowheads along the branching backbone.
def segment(x1,y1,x2,y2):
 arrow(x1,y1,x2,y2)
 tree[-1].find('p:spPr/a:ln/a:tailEnd',NS).set('type','none')
 new[-1]['plain']=True
segment(915,729,1645,729)
arrow(915,729,915,760);arrow(1260,729,1260,760)
shape(765,760,300,82,'LOCAL SPECIALIST / TOOL\nQwen / Llama / MediPhi\nOn-site record access',21,'E2EFD9','510604')
shape(1110,760,300,82,'CLOUD DISCLOSURE GATE\nPolicy + identifier removal\nTask-specific context budget',21,'FFFFFF','510604')
shape(1455,760,310,82,'APPROVED CLOUD MODEL\nProtected evidence payload\nOptional MedRAG knowledge',21,'FFFFFF','510604')
arrow(1410,801,1455,801)
segment(915,842,915,860);segment(1610,842,1610,860);segment(915,860,1610,860)
arrow(1275,860,1275,876)
shape(1005,876,540,55,'ANSWER + SOURCE EVIDENCE + DISCLOSURE RECORD\nClinical review / abstention',21,'FFFFFF','510604')
# Compact native PowerPoint table in IMPACT, followed by next actions.
impact=shapes[60].find('p:spPr/a:xfrm',NS)
impact.find('a:off',NS).set('y',str(976*12700))
impact.find('a:ext',NS).set('cy',str(160*12700))
rows=[
('Area','What we tried',34),
('Privacy','Regex, Presidio, pyDeid,\nLaya PHI fine-tuning',56),
('Evidence','Sections, lexical, PubMedBERT,\nLaya fine-tuning, calibration',56),
('RAG','MedRAG, BM25, MedCPT,\nFAISS, Jev/Laya reranking,\nusefulness fine-tuning',80),
('Routing','Jev/Kev, MediPhi, Qwen,\nLlama, disclosure menus',56),
('EMR','scispaCy / BC5CDR, medspaCy,\nSapBERT, graphs, scope',56),
('Checks','QA, leakage, bootstrap,\nablations, shift, repeated runs',56)
]
gf=el('p:graphicFrame'); nv=sub(gf,'p:nvGraphicFramePr');sub(nv,'p:cNvPr',id=250,name='Editable experiment summary table');sub(nv,'p:cNvGraphicFramePr');sub(nv,'p:nvPr')
xf=sub(gf,'p:xfrm');sub(xf,'a:off',x=23322462,y=566*12700);sub(xf,'a:ext',cx=6258653,cy=sum(row[2] for row in rows)*12700)
graphic=sub(gf,'a:graphic');gd=sub(graphic,'a:graphicData',uri='http://schemas.openxmlformats.org/drawingml/2006/table');tbl=sub(gd,'a:tbl');sub(tbl,'a:tblPr',firstRow=1,bandRow=0);grid=sub(tbl,'a:tblGrid')
widths=[100*12700,6258653-100*12700]
for w in widths:sub(grid,'a:gridCol',w=w)
for ri,(label,content,height) in enumerate(rows):
 tr=sub(tbl,'a:tr',h=height*12700)
 for ci,val in enumerate((label,content)):
  tc=sub(tr,'a:tc');tx=sub(tc,'a:txBody');sub(tx,'a:bodyPr',wrap='square');sub(tx,'a:lstStyle')
  for line in val.split('\n'):
   p=sub(tx,'a:p');pp=sub(p,'a:pPr',algn='l');sub(pp,'a:buNone');rr=sub(p,'a:r');rp=sub(rr,'a:rPr',lang='en-US',sz=2100,b=int(ri==0 or ci==0));sub(rp,'a:solidFill').append(el('a:srgbClr',val='510604' if ri==0 else '202020'));sub(rp,'a:latin',typeface='Calibri');sub(rr,'a:t').text=line
  pr=sub(tc,'a:tcPr',marL=76200,marR=76200,marT=38100,marB=38100,anchor='ctr')
  for side in ('a:lnL','a:lnR','a:lnT','a:lnB'):
   ln=sub(pr,side,w=6350);sub(ln,'a:solidFill').append(el('a:srgbClr',val='B8B8B8'));sub(ln,'a:prstDash',val='solid')
  sub(pr,'a:solidFill').append(el('a:srgbClr',val='EAD3D1' if ri==0 else 'ECECEC'))
tree.append(gf)

# Notes carry exact source lineage and distinctions between current code and proposed design.
notes=(ROOT/'.presentation-build/revision_notes.txt').read_text()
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
(ROOT/'.presentation-build/balanced_render_content.json').write_text(json.dumps({'changes':changes,'new':new},indent=2))
print(OUT)
