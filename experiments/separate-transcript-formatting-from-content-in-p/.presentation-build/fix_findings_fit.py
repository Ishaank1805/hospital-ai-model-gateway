from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from PIL import ImageFont
root=Path('/home/anivarth/college/sem5/TAH/project');src=root/'presentations/draft/Hospital_Model_Router_Kev_Clarified.pptx';dst=root/'presentations/draft/Hospital_Model_Router_Text_Fit_Fixed.pptx'
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
def sub(p,t,**kw):pre,tag=t.split(':');return E.SubElement(p,'{'+ns[pre]+'}'+tag,**{k:str(v) for k,v in kw.items()})
texts=[
'Fine-tuned Laya improved sentence selection, but not final answers.',
'MedRAG/Jev-RAG did not reliably help, even with fine-tuned Laya.',
'On MIRAGE, zero-shot Kev routing scored 54.3%; MediPhi-Instruct alone scored 57.6%. Routers should train on actual outputs.',
'Stronger models often needed more context; no reduced-disclosure menu qualified. Local full-note Llama-3B averaged 0.6 F1 points below the 32B reference.',
'Mention selection cut 30.26% of context with a 1.34-point F1 loss. A simpler lexical/section method performed similarly.'
]
with ZipFile(src) as z:entries=[(i,z.read(i.filename)) for i in z.infolist()]
output=[]
for info,data in entries:
 if info.filename=='ppt/slides/slide1.xml':
  r=E.fromstring(data);s=next(x for x in r.findall('p:cSld/p:spTree/p:sp',ns) if x.find('p:nvSpPr/p:cNvPr',ns).get('id')=='87')
  s.find('p:spPr/a:xfrm/a:ext',ns).set('cy',str(510*12700))
  bp=s.find('p:txBody/a:bodyPr',ns)
  for child in list(bp):
   if child.tag.split('}')[-1] in ('spAutoFit','normAutofit','noAutofit'):bp.remove(child)
  sub(bp,'a:noAutofit');bp.set('anchor','t');bp.set('lIns',str(6*12700));bp.set('rIns',str(6*12700));bp.set('tIns',str(3*12700));bp.set('bIns',str(3*12700))
  for p,text in zip(s.findall('p:txBody/a:p',ns),texts):
   p.find('a:r/a:t',ns).text=text;pp=p.find('a:pPr',ns)
   for tag in ('a:lnSpc','a:spcAft'):
    for c in pp.findall(tag,ns):pp.remove(c)
   # DrawingML paragraph property sequence: spacing precedes bullet definitions.
   ln=E.Element('{'+ns['a']+'}lnSpc');sub(ln,'a:spcPts',val=2800);pp.insert(0,ln)
   aft=E.Element('{'+ns['a']+'}spcAft');sub(aft,'a:spcPts',val=300);pp.insert(1,aft)
   rp=p.find('a:r/a:rPr',ns);rp.set('sz','2400')
   latin=rp.find('a:latin',ns)
   if latin is None:latin=sub(rp,'a:latin',typeface='Calibri')
   else:latin.set('typeface','Calibri')
  data=E.tostring(r,xml_declaration=True,encoding='UTF-8',standalone=True)
 output.append((info,data))
with ZipFile(dst,'w',ZIP_DEFLATED) as z:
 for info,data in output:z.writestr(info,data)
f=ImageFont.truetype(str(root/'.presentation-build/Calibri.ttf'),96);available=6086169/12700-12-230000/12700;total=0
for text in texts:
 lines=1;line=''
 for w in text.split():
  candidate=(line+' '+w).strip()
  if line and f.getlength(candidate)/4>available:lines+=1;line=w
  else:line=candidate
 total+=lines
height=total*28+len(texts)*3+6
assert height<=510,(total,height)
print(dst);print('Estimated text height:',height,'pt in a 510 pt fixed-height textbox; no automatic shape expansion.')
