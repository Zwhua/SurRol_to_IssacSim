import csv
from reportlab.pdfbase import pdfmetrics
title='两个平台分别用什么方法控制机械臂？'
intro='直接迁移时，两端都由强化学习模型决定动作。Isaac Sim 直接加载源模型，不重新训练。'
groups={(r['task'],r['tag']):r for r in csv.DictReader(open('evaluation_results/groups.csv',encoding='utf-8-sig'))}
def score(t,p):
 r=groups[t,p]
 return r['wins']+'/'+r['n']
main=[['任务','SurRoL / PyBullet 训练','Isaac Sim 直接测试']]
oracle=[['任务','PyBullet 脚本成功次数','Isaac 脚本成功次数']]
for t,name,method,num,steps in [('R','手术针到达','DDPG + HER','71254','5,000'),('F','固定抓取','DDPG + HER + BC','72411','20,000'),('P','随机抓取','DDPG + HER + BC','73501','30,000')]:
 main.append([name,method+'\n'+steps+' 步，成功 '+score(t,'BA'),'同一模型 '+num+'\n冻结权重，成功 '+score(t,'IA')])
 oracle.append([name,score(t,'BO'),score(t,'IO')])
notes=['DDPG 通过试错学习动作，HER 让模型从没完成目标的经历中学习。','BC 是行为克隆。两个抓取模型在训练时模仿过 Oracle 的示范，正式测试时独立决策。','固定抓取表中列首次结果。连续重复和起点扰动也用 72411，两端都由模型控制。']
second='Oracle 脚本单独测试，不计入强化学习成绩'
desc='Oracle 按人工编写的规则执行动作，无需训练。这里用它检查任务在两个平台能否完成。'
third='另外三组实验怎么读？'
other=['同预算重训：三项任务都在两端分别用 DDPG + HER 从头训练，每端每项 3 个种子，','每个种子训练 1,000 步，不加示范。上表的直接迁移成绩来自训练更久的历史模型。','监督适配：固定抓取的 T1 和随机抓取的 M1 用 Isaac 示范继续训练，测试由模型控制。','开环重放：Isaac 逐步执行源模型记录的动作，用于检查轨迹差异。']
source='数据来源    evaluation_results/groups.csv，reproducibility/audit.log，EXPERIMENT_STATUS.md'
def render(c,brief=False):
 def text(x,y,s,size=11,b=False,col='#15354A',width=547):
  f=('b' if b else 'r') if brief else ('bold' if b else 'cn')
  assert pdfmetrics.stringWidth(s,f,size)<width,s
  c.setFont(f,size);c.setFillColor(col);c.drawString(x,860-y,s)
 def rect(y,h,col):
  c.setFillColor(col);c.rect(38,860-y-h,544,h,fill=1,stroke=0)
 def grid(y,rows,h):
  for j,row in enumerate(rows):
   height=h if j else 32
   rect(y,height-1,'#15354A' if not j else '#E9F4F4' if j%2 else '#F2F6F9')
   for k,val in enumerate(row):
    for i,line in enumerate(val.splitlines()):
     text([49,175,388][k],y+20+17*i,line,11,j==0 or k==0,'#FFFFFF' if not j else '#15354A',[120,207,188][k])
   y+=height
 text(38,39,'SURROL    /    ISAAC SIM                     训练与控制方法                                    '+('03 / 03' if brief else '15 / 15'),10,True,'#00756B')
 text(38,84,title,23,True)
 text(38,113,intro)
 grid(134,main,49)
 for j,s in enumerate(notes):text(38,336+j*21,s)
 text(38,425,second,16,True)
 text(38,452,desc)
 grid(470,oracle,32)
 text(38,641,third,16,True)
 for j,s in enumerate(other):text(38,671+24*j,s)
 text(38,814,source,9,False,'#486475')
 c.showPage()
def word(d):
 from docx.shared import Pt,Inches
 from docx.oxml import OxmlElement
 from docx.oxml.ns import qn
 def grid(rows):
  tab=d.add_table(rows=0,cols=3);tab.style='Table Grid'
  for j,row in enumerate(rows):
   for cell,v in zip(tab.add_row().cells,row):
    p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
    run=p.add_run(v);run.font.size=Pt(9.5);run.bold=not j
    if not j:
     el=OxmlElement('w:shd');el.set(qn('w:fill'),'D6EBEA');cell._tc.get_or_add_tcPr().append(el)
 d.add_page_break();d.add_heading(title,1);d.add_paragraph(intro);grid(main)
 d.add_paragraph('\n'.join(notes));d.add_heading(second,2);d.add_paragraph(desc);grid(oracle)
 d.add_heading(third,2);d.add_paragraph(other[0]+other[1]+'\n'+'\n'.join(other[2:]));d.add_paragraph(source).runs[0].font.size=Pt(8)

