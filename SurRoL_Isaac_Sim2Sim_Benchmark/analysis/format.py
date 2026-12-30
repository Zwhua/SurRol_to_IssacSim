import json,os,csv,zipfile,fitz
from pathlib import Path as P
from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.oxml.ns import qn
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from PIL import Image
for name,f in [('cn','msyh'),('bold','msyhbd')]:fm.registerFont(TTFont(name,'C:/Windows/Fonts/'+f+'.ttc'))
pdf='FINAL_TECHNICAL_REPORT.pdf'
c=canvas.Canvas(pdf,pagesize=(620,875));c.setTitle('SurRoL 迁移到 Isaac Sim 后的策略表现')
def line(x,y,s,size=11,font='cn',color='#183b4b'):
 c.setFillColor(color);c.setFont(font,size);c.drawString(x,y,s)
def wrap(s,y,size=11,font='cn',space=18):
 for para in s.splitlines():
  row=''
  for v in para:
   if fm.stringWidth(row+v,font,size)>526:
    line(44,y,row,size,font);y-=space;row=''
   row+=v
  line(44,y,row,size,font);y-=space+6
 return y
d=Document()
sec=d.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(12);sec.top_margin=sec.bottom_margin=Inches(.72)
for st in ['Normal','Heading 1','Subtitle']:
 s=d.styles[st];s.font.name='Microsoft YaHei';s._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑')
 s.font.size=Pt({'Normal':10.5,'Heading 1':20,'Subtitle':13}[st])
 s.font.color.rgb=RGBColor.from_string('15394B' if st!='Subtitle' else '087672')
 s.paragraph_format.line_spacing=1.28
sec.header.paragraphs[0].text='SURROL    /    ISAAC SIM                                        跨仿真平台性能保留评估'
items=json.loads(P('reports/content.json').read_text(encoding='utf8'))
items[0]['body']+='\n??????????????????????????? Oracle ?????? 15 ??'
for i,r in enumerate(items,1):
 if i>1:d.add_page_break()
 d.add_heading(r['title'],1);d.add_paragraph(r['lead'],'Subtitle')
 for q in r['body'].splitlines():d.add_paragraph(q)
 file='figures/'+r['fig']+'.png'
 d.add_picture(file,width=Inches(4.3 if i==12 else 6.1))
 d.add_paragraph('资料来源  '+r['source']).runs[0].font.size=Pt(8)
 line(44,830,'SURROL    /    ISAAC SIM                                     2026.12.14     研究报告     %02d'%i,10,'bold','#107970')
 line(44,778,r['title'],20,'bold')
 y=wrap(r['lead'],738,13,'bold',21)
 y=wrap(r['body'],y-10,10.5 if i==12 else 11,'cn',16 if i==12 else 18)
 w,h=Image.open(file).size
 scale=min(526/w,(y-105)/h)
 assert scale>0
 c.drawImage(file,(620-w*scale)/2,94,width=w*scale,height=h*scale)
 wrap('资料来源  '+r['source'],57,8.5,'cn',12)
 c.showPage()
import methods
methods.render(c);methods.word(d)
c.save();d.save('FINAL_RESEARCH_REPORT.docx')
for f in ['FINAL_RESEARCH_REPORT.docx','presentation/逐页讲述稿.docx']:
 if f.startswith('presentation'):
  d=Document()
  for i,r in enumerate(items,1):
   if i%2 and i>1:d.add_page_break()
   d.add_heading('%02d  '%i+r['title'],2)
   for text in (r['lead'],r['cue']):
    a=d.add_paragraph(text).runs[0];a.font.size=Pt(11);a.font.name='Microsoft YaHei';a._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑')
  d.save(f)
 assert zipfile.ZipFile(f).testzip()==None
doc=fitz.open(pdf);assert len(doc)==len(items)+1
thumb=Image.new('RGB',(5*186,3*263),'#dee7eb')
for j,page in enumerate(doc):
 pix=page.get_pixmap(matrix=fitz.Matrix(.3,.3));thumb.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(j%5*186,j//5*263))
thumb.save('reproducibility/pdf_preview.png')
print(len(doc),len(P('presentation/逐页讲述稿.md').read_text(encoding='utf8')))

