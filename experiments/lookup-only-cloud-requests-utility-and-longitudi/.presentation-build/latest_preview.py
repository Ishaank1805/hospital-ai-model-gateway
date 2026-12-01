from zipfile import ZipFile
from lxml import etree as E
from PIL import ImageFont
from pathlib import Path
import json,base64,html
root=Path('/home/anivarth/college/sem5/TAH/project');b=root/'.presentation-build'
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
d=json.loads((b/'balanced_render_content.json').read_text());out=['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="2383.25" height="1684.75" viewBox="0 0 2383.25 1684.75"><defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill="#510604"/></marker></defs>']
out.append('<image width="2383.25" height="1684.75" xlink:href="data:image/png;base64,'+base64.b64encode(Path('/tmp/tah-template.png').read_bytes()).decode()+'"/>')
with ZipFile(root/'presentations/draft/Hospital_Model_Router_Latest_Findings.pptx') as z: r=E.fromstring(z.read('ppt/slides/slide1.xml'))
shapes={s.find('p:nvSpPr/p:cNvPr',ns).get('id'):s for s in r.findall('p:cSld/p:spTree/p:sp',ns)}
# Read current text and layout directly from the revised PPTX.
for ident in d['changes']:
 d['changes'][ident]=[''.join(p.xpath('.//a:t/text()',namespaces=ns)) for p in shapes[ident].findall('p:txBody/a:p',ns)]
heading=shapes['251'];xf=heading.find('p:spPr/a:xfrm',ns)
d['new'].append(dict(x=int(xf.find('a:off',ns).get('x'))/12700,y=int(xf.find('a:off',ns).get('y'))/12700,w=int(xf.find('a:ext',ns).get('cx'))/12700,h=38,text="What's next",size=28,fill=None,line=None,dashed=False,bold=True,align='left'))
fontpath=str(b/'Calibri.ttf');issues=[]
def wrap(text,size,width):
 f=ImageFont.truetype(fontpath,round(size*4)); lines=[]
 for part in text.split('\n'):
  line=''
  for word in part.split():
   candidate=(line+' '+word).strip()
   if line and f.getlength(candidate)/4>width: lines.append(line);line=word
   else:line=candidate
  lines.append(line)
 return lines

def text(x,y,w,txt,size,center=False,bold=False,leading=None):
 lines=wrap(txt,size,w);lh=leading or size*1.16
 for i,line in enumerate(lines):
  out.append(f'<text x="{x+w/2 if center else x}" y="{y+size+i*lh}" font-family="Calibri, sans-serif" font-size="{size}" font-weight="{"bold" if bold else "normal"}" text-anchor="{"middle" if center else "start"}" fill="#202020">{html.escape(line)}</text>')
 return len(lines)*lh
bounds={'18':745,'25':533,'33':1570,'11':1575,'87':1575,'60':1147,'44':1310,'45':1575,'8':170,'5':228,'3':1670}
out.append('<rect x="1836.4" y="563.7" width="493" height="585" fill="#ececec"/>')
for id,lines in d['changes'].items():
 s=shapes[id];off=s.find('p:spPr/a:xfrm/a:off',ns);ext=s.find('p:spPr/a:xfrm/a:ext',ns);x=int(off.get('x'))/12700;y=int(off.get('y'))/12700;w=int(ext.get('cx'))/12700;h=int(ext.get('cy'))/12700
 fill='#ececec' if id in ('18','33','60','44','45') else '#e2efd9' if id in ('11','87') else '#db817f' if id in ('8','5') else '#fafafa' if id in ('25','52') else '#ffffff'
 eraseh=max(h,bounds.get(id,y+h)-y)
 out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{eraseh}" fill="{fill}"/>')
 size=60 if id=='8' else 32 if id=='5' else 20 if id=='45' else 26 if id in ('33','11','87') else 28
 yy=y+3
 for line in lines:
  bullets=id in ('18','25','11','87','60')
  height=text(x+12,yy,w-23,('• ' if bullets else '')+line,size,bold=id=='8',leading=20.5 if id=='45' else None); yy+=height+(4 if id=='87' else 6 if bullets else 11 if id=='33' else 0)
 text_bottom=yy-(4 if id=='87' and lines else 6 if bullets and lines else 11 if id=='33' and lines else 0)
 if text_bottom>bounds.get(id,9999):issues.append((id,round(text_bottom),bounds[id]))
for s in d['new']:
 if 'arrow' in s:
  x1,y1,x2,y2=s['arrow'];out.append(f'<path d="M{x1},{y1} L{x2},{y2}" fill="none" stroke="#510604" stroke-width="1.5" marker-end="{'none' if s.get('plain') else 'url(#arrow)'}"/>');continue
 x,y,w,h=s['x'],s['y'],s['w'],s['h'];dash='stroke-dasharray="5 4"' if s['dashed'] else ''
 out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{("#"+s["fill"]) if s["fill"] else "none"}" stroke="{("#"+s["line"]) if s["line"] else "none"}" {dash}/>')
 if s['line']:
  paras=s['text'].split('\n'); sizes=[21 if paras[0].startswith('ANSWER +') else 22]+[18 if paras[0].startswith('ANSWER +') else 20]*(len(paras)-1)
  gap=3 if paras[0].startswith('ANSWER +') else 4
  height=sum(len(wrap(t,sz,w-12))*sz*1.16 for t,sz in zip(paras,sizes))+gap
  if height>h-6:issues.append(('diagram fit',paras[0],round(height),h))
  yy=y+(h-height)/2-2
  for pi,(t,sz) in enumerate(zip(paras,sizes)):
   yy+=text(x+6,yy,w-12,t,sz,True,pi==0)
   if pi==0:yy+=gap
 else:
  lines=wrap(s['text'],s['size'],w-12);height=len(lines)*s['size']*1.16
  text(x+6,y+max(0,(h-height)/2)-2,w-12,s['text'],s['size'],s['align']=='ctr',s['bold'])

for gf in r.findall('p:cSld/p:spTree/p:graphicFrame',ns):
 xf=gf.find('p:xfrm',ns); xx=int(xf.find('a:off',ns).get('x'))/12700; yy=int(xf.find('a:off',ns).get('y'))/12700
 tbl=gf.find('a:graphic/a:graphicData/a:tbl',ns); widths=[int(c.get('w'))/12700 for c in tbl.findall('a:tblGrid/a:gridCol',ns)]
 for ri,row in enumerate(tbl.findall('a:tr',ns)):
  height=int(row.get('h'))/12700; x=xx
  for ci,cell in enumerate(row.findall('a:tc',ns)):
   fill='#EAD3D1' if ri==0 else '#ECECEC'
   out.append(f'<rect x="{x}" y="{yy}" width="{widths[ci]}" height="{height}" fill="{fill}" stroke="#b8b8b8" stroke-width="0.5"/>')
   txt='\n'.join(''.join(p.xpath('.//a:t/text()',namespaces=ns)) for p in cell.findall('a:txBody/a:p',ns))
   lines=wrap(txt,20,widths[ci]-8); th=len(lines)*22
   if th>height-4: issues.append(('table cell',ri,ci,round(th),height))
   text(x+4,yy+(height-th)/2-2,widths[ci]-8,txt,20,bold=ri==0 or ci==0,leading=22)
   x+=widths[ci]
  yy+=height

out.append('</svg>');(b/'latest-preview.svg').write_text(''.join(out));print('Approximate text-fit findings:',issues)
