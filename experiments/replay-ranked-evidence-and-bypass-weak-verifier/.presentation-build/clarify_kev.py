from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
root=Path('/home/anivarth/college/sem5/TAH/project');src=root/'presentations/draft/Hospital_Model_Router_Latest_Findings.pptx';dst=root/'presentations/draft/Hospital_Model_Router_Kev_Clarified.pptx'
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
with ZipFile(src) as z:parts=[(i,z.read(i.filename)) for i in z.infolist()]
out=[]
for info,data in parts:
 if info.filename=='ppt/slides/slide1.xml':
  r=E.fromstring(data);sh={int(s.find('p:nvSpPr/p:cNvPr',ns).get('id')):s for s in r.findall('p:cSld/p:spTree/p:sp',ns)}
  body=sh[45].find('p:txBody',ns)
  for p in body.findall('a:p',ns):
   if 'Stronger Models Need More' in ''.join(p.xpath('.//a:t/text()',namespaces=ns)):body.remove(p)
  p=sh[87].findall('p:txBody/a:p',ns)[2];texts=p.findall('.//a:t',ns)
  texts[0].text='On MIRAGE, zero-shot Kev routing scored 54.3%; the best model, MediPhi-Instruct, scored 57.6%. We should train routers on actual outputs.'
  for t in texts[1:]:t.text=''
  for p in sh[87].findall('p:txBody/a:p',ns):
   spacing=p.find('a:pPr/a:spcAft/a:spcPts',ns)
   if spacing is not None:spacing.set('val','150')
  data=E.tostring(r,xml_declaration=True,encoding='UTF-8',standalone=True)
 out.append((info,data))
with ZipFile(dst,'w',ZIP_DEFLATED) as z:
 for info,data in out:z.writestr(info,data)
print(dst)
