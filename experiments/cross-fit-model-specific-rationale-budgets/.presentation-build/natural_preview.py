from zipfile import ZipFile
from lxml import etree as E
from PIL import ImageFont
from pathlib import Path
import json,base64,html
root=Path('/home/anivarth/college/sem5/TAH/project');b=root/'.presentation-build'
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
d=json.loads((b/'natural_render_content.json').read_text());out=['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="2383.25" height="1684.75" viewBox="0 0 2383.25 1684.75"><defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill="#510604"/></marker></defs>']
out.append('<image width="2383.25" height="1684.75" xlink:href="data:image/png;base64,'+base64.b64encode(Path('/tmp/tah-template.png').read_bytes()).decode()+'"/>')
with ZipFile(root/'presentations/draft/Hospital_Model_Router_Revised_Prose.pptx') as z: r=E.fromstring(z.read('ppt/slides/slide1.xml'))
shapes={s.find('p:nvSpPr/p:cNvPr',ns).get('id'):s for s in r.findall('p:cSld/p:spTree/p:sp',ns)}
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

def text(x,y,w,txt,size,center=False,bold=False):
 lines=wrap(txt,size,w);lh=size*1.16
 for i,line in enumerate(lines):
  out.append(f'<text x="{x+w/2 if center else x}" y="{y+size+i*lh}" font-family="Calibri, sans-serif" font-size="{size}" font-weight="{"bold" if bold else "normal"}" text-anchor="{"middle" if center else "start"}" fill="#202020">{html.escape(line)}</text>')
 return len(lines)*lh
bounds={'18':745,'25':533,'33':1570,'11':1575,'87':1575,'60':1147,'44':1310,'45':1575,'8':170,'5':228,'3':1670}
for id,lines in d['changes'].items():
 s=shapes[id];off=s.find('p:spPr/a:xfrm/a:off',ns);ext=s.find('p:spPr/a:xfrm/a:ext',ns);x=int(off.get('x'))/12700;y=int(off.get('y'))/12700;w=int(ext.get('cx'))/12700;h=int(ext.get('cy'))/12700
 fill='#ececec' if id in ('18','33','60','44','45') else '#e2efd9' if id in ('11','87') else '#db817f' if id in ('8','5') else '#fafafa' if id in ('25','52') else '#ffffff'
 eraseh=max(h,bounds.get(id,y+h)-y)
 out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{eraseh}" fill="{fill}"/>')
 size=60 if id=='8' else 32 if id=='5' else 26 if id in ('33','11','87') else 28
 yy=y+3
 for line in lines:
  bullets=id in ('18','25','33','11','87','60')
  height=text(x+12,yy,w-23,line,size,bold=id=='8'); yy+=height+(11 if bullets else 0)
 text_bottom=yy-(11 if id in ('18','25','33','11','87','60') and lines else 0)
 if text_bottom>bounds.get(id,9999):issues.append((id,round(text_bottom),bounds[id]))
for s in d['new']:
 if 'arrow' in s:
  x1,y1,x2,y2=s['arrow'];out.append(f'<path d="M{x1},{y1} L{x2},{y2}" fill="none" stroke="#510604" stroke-width="1.5" marker-end="{'none' if s.get('plain') else 'url(#arrow)'}"/>');continue
 x,y,w,h=s['x'],s['y'],s['w'],s['h'];dash='stroke-dasharray="5 4"' if s['dashed'] else ''
 out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{("#"+s["fill"]) if s["fill"] else "none"}" stroke="{("#"+s["line"]) if s["line"] else "none"}" {dash}/>')
 lines=wrap(s['text'],s['size'],w-12);height=len(lines)*s['size']*1.16
 if height>h+3:issues.append(('diagram',s['text'][:20],round(height),round(h)))
 text(x+6,y+max(0,(h-height)/2)-2,w-12,s['text'],s['size'],s['align']=='ctr',s['bold'])
out.append('</svg>');(b/'natural-preview.svg').write_text(''.join(out));print('Approximate text-fit findings:',issues)
