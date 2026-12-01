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
