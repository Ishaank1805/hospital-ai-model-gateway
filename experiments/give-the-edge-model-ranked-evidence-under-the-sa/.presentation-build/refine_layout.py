from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from copy import deepcopy
from lxml import etree as E
from PIL import ImageFont
import json
root=Path('/home/anivarth/college/sem5/TAH/project')
src=root/'presentations/draft/Hospital_Model_Router_Balanced_Final.pptx';dst=root/'presentations/draft/Hospital_Model_Router_Refined_Layout.pptx'
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
def q(t):return '{'+ns[t.split(':')[0]]+'}'+t.split(':')[1]
def sub(p,t,**kw):return E.SubElement(p,q(t),**{k:str(v) for k,v in kw.items()})
with ZipFile(src) as z: parts={i.filename:(i,z.read(i.filename)) for i in z.infolist()}
r=E.fromstring(parts['ppt/slides/slide1.xml'][1]);tree=r.find('p:cSld/p:spTree',ns)
shapes={int(s.find('p:nvSpPr/p:cNvPr',ns).get('id')):s for s in tree.findall('p:sp',ns)}
table_frame=tree.find('p:graphicFrame',ns);tbl=table_frame.find('a:graphic/a:graphicData/a:tbl',ns)
rows=tbl.findall('a:tr',ns)
for tr in rows:
 if ''.join(tr.find('a:tc',ns).xpath('.//a:t/text()',namespaces=ns))=='Checks':tbl.remove(tr)
grid=tbl.find('a:tblGrid',ns);cols=grid.findall('a:gridCol',ns);total=sum(int(c.get('w')) for c in cols);cols[0].set('w',str(88*12700));cols[1].set('w',str(total-88*12700))
heights=[];font=ImageFont.truetype(str(root/'.presentation-build/Calibri.ttf'),80)
for i,row in enumerate(tbl.findall('a:tr',ns)):
 vals=[' '.join(cell.xpath('.//a:t/text()',namespaces=ns)) for cell in row.findall('a:tc',ns)]
 count=1;line=''
 for word in vals[1].split():
  candidate=(line+' '+word).strip()
  if line and font.getlength(candidate)/4>(total/12700-88-8):count+=1;line=word
  else:line=candidate
 height=28 if count==1 else 48;heights.append(height);row.set('h',str(height*12700))
 for j,(cell,val) in enumerate(zip(row.findall('a:tc',ns),vals)):
  body=cell.find('a:txBody',ns);old=body.find('a:p/a:r/a:rPr',ns);style=deepcopy(old)
  for p in body.findall('a:p',ns):body.remove(p)
  p=sub(body,'a:p');pp=sub(p,'a:pPr',algn='l');sub(pp,'a:buNone');sub(sub(pp,'a:lnSpc'),'a:spcPts',val=2200)
  run=sub(p,'a:r');style.set('sz','2000');run.append(style);sub(run,'a:t').text=val
  pr=cell.find('a:tcPr',ns)
  for attr in ('marL','marR'):pr.set(attr,str(4*12700))
  for attr in ('marT','marB'):pr.set(attr,str(2*12700))
table_frame.find('p:xfrm/a:ext',ns).set('cy',str(sum(heights)*12700))
# Style existing diagram paragraphs in place; geometry, connectors and wording are unchanged.
for ident,s in shapes.items():
 if ident<100:continue
 if s.find('p:spPr/a:ln/a:solidFill',ns) is None:continue
 paras=s.findall('p:txBody/a:p',ns)
 for i,p in enumerate(paras):
  for rp in p.findall('a:r/a:rPr',ns):rp.set('b','1' if i==0 else '0');rp.set('sz','2200' if i==0 else '2000')
  pp=p.find('a:pPr',ns)
  for old in pp.findall('a:spcAft',ns):pp.remove(old)
  if i==0:sub(sub(pp,'a:spcAft'),'a:spcPts',val=400)
 # Keep the long output heading on one line so it is clearly separated from its body.
 if 'ANSWER +' in ''.join(paras[0].xpath('.//a:t/text()',namespaces=ns)):
  for rp in paras[0].findall('a:r/a:rPr',ns):rp.set('sz','2100')
  for rp in paras[1].findall('a:r/a:rPr',ns):rp.set('sz','1800')
  paras[0].find('a:pPr/a:spcAft/a:spcPts',ns).set('val','300')
# Heading and next steps follow the compact table.
top=566+sum(heights)+22
heading=deepcopy(shapes[58]);heading.find('p:nvSpPr/p:cNvPr',ns).set('id','251');heading.find('p:nvSpPr/p:cNvPr',ns).set('name','What is next heading')
xf=heading.find('p:spPr/a:xfrm',ns);xf.find('a:off',ns).set('y',str(top*12700));xf.find('a:ext',ns).set('cy',str(38*12700))
texts=heading.findall('.//a:t',ns);texts[0].text="What's next"
for t in texts[1:]:t.text=''
for rp in heading.findall('.//a:rPr',ns):rp.set('b','1');rp.set('sz','2800')
tree.append(heading)
impact=shapes[60];xf=impact.find('p:spPr/a:xfrm',ns);xf.find('a:off',ns).set('y',str((top+46)*12700));xf.find('a:ext',ns).set('cy',str((1147-top-46)*12700))
body=impact.find('p:txBody',ns);paragraphs=body.findall('a:p',ns)
new=deepcopy(paragraphs[-1]);new.find('a:r/a:t',ns).text='Integrate multimodal specialist models for clinical text and medical images.'
body.insert(list(body).index(paragraphs[-1]),new)
# Small clarifications explain unfamiliar experiments without adding new claims.
clarifications={
 (33,3): 'We initially tested zero-shot Jev/Kev routing, giving it model descriptions to predict which model could answer each question. A single MediPhi model performed best, with accuracy of 57.6%.',
 (87,0): 'We chose clinical Presidio after it removed 93.8% of characters in planted patient identifiers.',
 (87,1): 'Laya fine-tuning improved its selection of relevant sentences, but did not improve final answers.',
 (87,2): 'Adding medical reference passages through MedRAG and Jev-RAG did not consistently improve answers. Retrieval must be judged by final answer quality.',
 (87,3): 'We initially tested zero-shot Jev/Kev routing from model-description cards. It scored 54.3% versus 57.6% for the best MediPhi model, and tied the best on MedQA at 80.5%. We should train routers on actual outputs.'
}
for (ident,index),text in clarifications.items():
 p=shapes[ident].findall('p:txBody/a:p',ns)[index]
 texts=p.findall('.//a:t',ns);texts[0].text=text
 for t in texts[1:]:t.text=''
parts['ppt/slides/slide1.xml']=(parts['ppt/slides/slide1.xml'][0],E.tostring(r,xml_declaration=True,encoding='UTF-8',standalone=True))
with ZipFile(dst,'w',ZIP_DEFLATED) as z:
 for info,data in parts.values():z.writestr(info,data)
print(dst);print('Table row heights:',heights,'Total:',sum(heights),'pt. Previous total: 394 pt.')
