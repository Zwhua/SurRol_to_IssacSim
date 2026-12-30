import csv,fitz
from collections import Counter
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as m
from reportlab.pdfbase.ttfonts import TTFont
def read(path):
 with open(path+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
pairs=read('evaluation_results/pairs')
rec=read('evaluation_results/recovery')
for t,v in [('R',[193,7,0,0]),('P',[54,60,11,75]),('FD',[20,0,0,0]),('FJ',[3,15,0,2]),('F8',[0,1,0,0])]:
 z=Counter(r['B']+r['I'] for r in pairs if r['case'].startswith(t))
 assert [z[k] for k in ['11','10','01','00']]==v
assert Counter(x['base']+x['adapt'] for x in rec if x['case'][0]=='P')=={'11':10,'10':2,'01':11,'00':7}
db={(r['case'],r['tag']):r for r in read('EXPERIMENT_MANIFEST')}
for r in pairs:
 for k in 'BI':assert db[r['case'],k+'A']['success']==r[k]
lost=[db[x['case'],'IA'] for x in pairs if x['case'][0]=='P' and x['B']+x['I']=='10']
assert [sum(int(r[k]) for r in lost) for k in ['approach','contact','grasp']]==[60,39,8]
for a,b in [('r','msyh'),('b','msyhbd')]:m.registerFont(TTFont(a,'C:/Windows/Fonts/'+b+'.ttc'))
from pathlib import Path
from PIL import Image
path=Path('reports/跨平台实验对比简报.pdf')
out=path.with_suffix('.new.pdf')
c=canvas.Canvas(str(out),pagesize=(640,860))
c.setTitle('从 SurRoL 到 Isaac Sim：三项任务的成功率对比')
blue='#1668B2';dark='#374350';ink='#182431';mid='#566473';rule='#DFE5EB'
def txt(x,y,s,sz=12,col=ink,b=False,align='l'):
 f='b' if b else 'r';w=m.stringWidth(s,f,sz)
 x-=w*{'l':0,'c':.5,'r':1}[align]
 assert x>=20 and x+w<=620,(s,x+w)
 c.setFillColor(col);c.setFont(f,sz);c.drawString(x,860-y,s)
def rect(x,y,w,h,color):
 if w>0:c.setFillColor(color);c.rect(x,860-y-h,w,h,fill=1,stroke=0)
def head(i,label,title,sub):
 txt(40,40,'SurRoL   /   Isaac Sim     '+label,11,mid,True)
 txt(600,40,f'0{i}   /   04',11,mid,True,'r')
 rect(40,54,560,1,rule)
 txt(40,101,title,24,ink,True)
 txt(40,133,sub,12,mid)
 for x,col,s in [(181 if i==1 else 40,blue,'PyBullet（源平台）'),(393 if i==1 else 215,dark,'Isaac Sim（迁移平台）')]:
  rect(x,164,12,12,col);txt(x+19,175,s,12,col,True)
def foot(source):
 rect(40,798,560,1,rule);txt(40,823,'2026.12.14 实测    /    '+source,9,mid);c.showPage()
def label(a,n):return f'{a/n*100:g}%   ({a}/{n})'
def group(y,name,nums,n,annotation='',h=17):
 txt(40,y,name,14,ink,True)
 if annotation:txt(600,y,annotation,11,mid,False,'r')
 for i,(a,col) in enumerate(zip(nums,[blue,dark])):
  yy=y+13+i*(h+8);rect(40,yy,409,h,'#F0F3F5');rect(40,yy,409*a/n,h,col)
  txt(600,yy+h*.8,label(a,n),12,col,True,'r')
def scores(t,pol='A'):
 return [int(g[t,p+pol]['wins']) for p in 'BI']
g={(x['task'],x['tag']):x for x in read('evaluation_results/groups')}
head(1,'实验条件','两端都用强化学习模型，脚本在哪一步用？','主实验将同一个模型从 PyBullet 直接移到 Isaac Sim。测试时，模型自己决定每一步动作。')
def row(y,name,left,right):
 txt(40,y,name,11,mid,True);txt(181,y,left,11,blue,True);txt(393,y,right,11,dark,True)
 rect(40,y+12,560,.6,rule)
row(210,'运行环境','SurRoL / Ubuntu（WSL）','Isaac Sim 5.1 / Windows')
row(245,'物理计算','Bullet，CPU 单环境','PhysX，CPU 单环境')
row(280,'机械臂和单位','PSM 原模型，长度放大 5 倍','同源 PSM，换算为米')
row(315,'直接测试时谁控制','已训练的强化学习模型','同一模型，参数不变')
txt(40,353,'共同条件',14,ink,True)
txt(40,379,'同一台电脑，使用相同的针释放位置、朝向和目标。每回合 50 步，每步 0.2 秒。',11.5)
txt(40,401,'到达要求最后一步误差小于 5 毫米。抓针还要提起超过 5 毫米，最后 5 步保持夹持并达标。',11.5)
txt(40,429,'仍有差异：两端分别让针落稳，抓取开始时针标记相差约 1.77 毫米。机械臂控制和接触计算也不同。',10.5,mid)
rect(40,449,560,1,rule)
txt(40,485,'从训练到测试，谁在控制机械臂？',17,ink,True)
for j,(name,one,two) in enumerate([
('训练源模型','源模型在 PyBullet 训练。到达靠强化学习试错，固定和随机抓取还会模仿','Oracle 脚本提供的动作示范。Oracle 是按人工规则执行动作的程序。'),
('直接迁移','第 2、3 页的操作都由强化学习模型完成。两端都没有脚本纠正动作，','Isaac 也没有重新训练。仿真程序负责执行动作、记录轨迹和评分。'),
('单独测脚本','第 4 页的 Oracle 对照组在两端都由脚本控制，全程不调用学习模型。','这组用来检查任务能否完成，成绩单独统计。'),
('适配后复测','第 4 页末尾比较随机抓针适配前后。用 Isaac 示范数据继续训练模型，','再让模型独立完成相同的 30 个场景。结果不计入直接迁移成绩。')]):
 y=524+j*62
 txt(40,y,name,12,ink,True);txt(156,y,one,11);txt(156,y+21,two,11)
txt(40,776,'另做的同预算训练中，两端三项任务均从头用强化学习训练 1,000 步，不加脚本示范。结果见技术报告。',10,mid)
foot('ENVIRONMENT_MAPPING.md、EXPERIMENT_PROTOCOL.md、EXPERIMENT_STATUS.md')
head(2,'直接迁移｜强化学习控制','随机抓针成功率下降 24.5 个百分点','到达成功率只下降 3.5 个百分点。每项任务在两端使用同一模型，测试时没有脚本辅助。')
for j,(t,name,n,meta) in enumerate([('R','手术针到达',200,'少成功 7 次'),('P','随机位置抓针',200,'少成功 49 次'),('FJ','固定针位，改变机械臂起点',20,'少成功 15 次'),('FD','固定针位，重复同一起点',20,'只有一种布局')]):
 group(219+j*107,name,scores(t),n,meta,20)
rect(40,642,560,1,rule)
txt(40,680,'为什么固定抓取有两组结果？',16,ink,True)
txt(40,712,'连续重复同一布局时，两端都成功了 20 次。改变机械臂的起点后，Isaac 只成功 3 次。')
txt(40,738,'首次单独测试时，PyBullet 成功，Isaac 失败。固定布局的成绩随运行批次变化。')
txt(40,770,'读图方法：每条柱从 0% 画到实际成功率，浅灰底的右端为 100%。括号内是成功次数 / 测试次数。',10,mid)
foot('FINAL_RESULTS.csv、evaluation_results/fixed_extra.csv。固定扰动与重复分开统计。')
head(3,'随机抓针｜强化学习控制','两端都能靠近针，差距主要出现在夹持时','对照相同的 200 个场景。每一组都以 200 次为分母，统计该动作在回合中是否发生。')
for j,(key,name) in enumerate([('approach','靠近手术针'),('contact','两个夹指同时接触针'),('grasp','建立抓取约束'),('lift','把针提起超过 5 毫米'),('success','完成任务并保持到最后')]):
 vals=[sum(int(db[x['case'],p+'A'][key]) for x in pairs if x['case'][0]=='P') for p in 'BI']
 group(216+j*86,name,vals,200,f'相差 {abs(vals[0]-vals[1])/2:g} 个百分点',14)
rect(40,638,560,1,rule)
txt(40,675,'60 次原本成功、迁移后失败，其中 52 次没能夹住针',16,ink,True)
txt(40,705,'21 次没记录到双指同时接触，31 次接触后没有建立抓取约束。其余 8 次在后续环节失败。',11.5)
txt(40,735,'原来成功的 114 个场景中，54 个仍成功，占 47.4%。另有 11 个场景只在 Isaac 成功。',11.5)
txt(40,763,'把这 11 个新成功也算上，Isaac 共成功 65 次，总体表现保留了 65 ÷ 114 ≈ 57.0%。',11.5)
foot('EXPERIMENT_MANIFEST.csv、evaluation_results/pairs.csv。接触按每个控制步结束时的状态统计。')
head(4,'独立对照｜脚本与模型','脚本能完成任务，模型能做到吗？','这里单独比较同一批场景。Oracle 按人工规则控制，强化学习模型根据当前观测决定动作。')
for j,(t,name,n) in enumerate([('R','到达手术针',10),('F','固定抓针',1),('P','随机抓针',10)]):
 ids=sorted(x['case'] for x in pairs if x['case'].startswith(t if t!='F' else 'F8'))[:n]
 y=213+j*117
 txt(40,y,name,14,ink,True)
 txt(600,y,['DDPG + HER，训练 5,000 步','DDPG + HER + BC，训练 20,000 步','DDPG + HER + BC，训练 30,000 步'][j],11,mid,False,'r')
 for z,(pol,tag) in enumerate([('O','Oracle 脚本'),('A','强化学习')]):
  txt(40,y+37+42*z,tag,11,ink,True)
  for i,(p,col) in enumerate(zip('BI',[blue,dark])):
   yy=y+15+42*z+i*18
   a=sum(int(db[k,p+pol]['success']) for k in ids)
   rect(139,yy,325,12,'#F0F3F5');rect(139,yy,325*a/n,12,col)
   txt(600,yy+11,label(a,n),11,col,True,'r')
txt(40,566,'只取有脚本对照的场景。固定抓针只有首次 1 对，其他两项各取前 10 对，不能代替第 2 页的结果。',10,mid)
rect(40,583,560,1,rule)
txt(40,616,'模型在哪儿学？',15,ink,True)
txt(40,642,'三项模型都在 PyBullet 训练，再原样放入 Isaac。DDPG + HER 通过试错学习。',11.5)
txt(40,665,'抓取还用了 BC，即在训练时模仿脚本示范。测试时由模型自己操作。',11.5)
txt(40,704,'另做适配后，随机抓针从 40% 提高到 70%',15,ink,True)
for j,(name,a) in enumerate([('Isaac 适配前',12),('Isaac 适配后',21)]):
 y=720+j*25;txt(40,y+13,name,11,ink,True);rect(139,y,325,15,'#F0F3F5');rect(139,y,325*a/30,15,dark);txt(600,y+13,label(a,30),11,dark,True,'r')
txt(40,784,'这一组用 Isaac 示范继续训练，在相同 30 个场景中复测，净增 9 次成功。',10,mid)
foot('EXPERIMENT_MANIFEST.csv、evaluation_results/recovery.csv。适配成绩单独统计。')
c.save()
doc=fitz.open(out);assert len(doc)==4 and all('/04' in p.get_text().replace(' ','') for p in doc)
im=Image.new('RGB',(896,1204),'white')
for j,p in enumerate(doc):
 pix=p.get_pixmap(matrix=fitz.Matrix(.7,.7));im.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(448*(j%2),602*(j//2)))
doc.close()
im.save('reproducibility/brief_preview.png')
out.replace(path)
print('Verified',len(pairs),'pairs')
