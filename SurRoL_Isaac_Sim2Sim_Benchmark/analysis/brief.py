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
path='reports/跨平台实验对比简报.pdf'
c=canvas.Canvas(path,pagesize=(640,860));c.setTitle('从 SurRoL 到 Isaac Sim｜跨平台实验对比简报')
ink='#15354A';muted='#486475';blue='#17649B';orange='#B74822';teal='#00756B'
def box(x,y,w,h,col):
 c.setFillColor(col);c.rect(x,860-y-h,w,h,fill=1,stroke=0)
def txt(x,y,s,size=12,color=ink,b=False,right=False):
 f='b' if b else 'r';w=m.stringWidth(s,f,size)
 if right:x-=w
 assert x+w<=613,(s,x+w)
 c.setFont(f,size);c.setFillColor(color);c.drawString(x,860-y,s)
def head(i,title,sub):
 box(0,0,640,6,teal)
 txt(38,39,'机器人学习研究组会    /    仿真平台迁移实验',10,teal,True)
 txt(602,39,'2026.12.15     %02d / 03'%i,10,muted,False,True)
 txt(38,89,title,25,ink,True);txt(38,121,sub,12,muted)
def foot(s):
 box(38,801,564,1,'#C9D9DD');txt(38,821,s,9,muted)
 txt(38,840,'2026 年 12 月 14 日实测数据。结论限于本项目的仿真任务与模型，尚未进行真机验证。',9,muted)
 c.showPage()
head(1,'换到 Isaac Sim 后，到达表现接近，抓取更难','将 PyBullet 训练好的策略直接放进 Isaac Sim。两端使用相同的权重、目标和成功标准。')
txt(38,166,'同一批测试，机器人能成功多少次？',17,ink,True)
for x,col,s in [(373,blue,'PyBullet'),(479,orange,'Isaac Sim')]:
 box(x,155,11,11,col);txt(x+17,165,s,10,col,True)
for j,(label,n,a,b) in enumerate([('到达手术针',200,200,193),('随机位置抓针',200,114,65),('固定针位，机械臂起点有扰动',20,18,3)]):
 y=203+91*j
 txt(38,y,label,13,ink,True);txt(600,y,'下降 %g 个百分点'%((a-b)*100/n),12,orange,True,True)
 for i,(v,col) in enumerate([(a,blue),(b,orange)]):
  h=y+12+i*22;box(38,h,398,13,'#E9F0F3');box(38,h,398*v/n,13,col)
  txt(600,h+12,f'{v}/{n}   ({100*v/n:g}%)',11,col,True,True)
box(38,465,564,86,'#EAF5F3')
txt(52,492,'固定针位的三种测试要分开看',14,teal,True)
txt(52,515,'首次测试，PyBullet 成功，Isaac 失败。随后在同一布局连续重复 20 次，两端都成功。',11)
txt(52,535,'上图第三组额外改变了机械臂起点。它衡量抗扰动能力，不能与前两组混算。',11)
txt(38,595,'怎样算成功？',16,ink,True)
txt(38,624,'到达：第 50 步结束时，工具尖端距离目标小于 5 毫米。',12)
txt(38,650,'抓取：夹住针并提升超过 5 毫米，最后 5 步持续闭爪、接触、持针且在目标范围内。',12)
txt(38,695,'为什么到达也会失败？',16,ink,True)
txt(38,724,'Isaac 失败的 7 次都曾到达目标，但到最后一步时又移出了允许范围。',12)
txt(38,750,'这 7 次的最终误差为 5.13 至 6.21 毫米。只看是否碰到过目标，会漏掉这些失败。',12)
foot('数据来源    FINAL_RESULTS.csv、evaluation_results/fixed_extra.csv、EXPERIMENT_MANIFEST.csv')
head(2,'随机抓针少成功了 49 次，差在哪里？','200 个起始场景逐一对应。PyBullet 成功 114 次，Isaac 成功 65 次，成功率从 57.0% 降至 32.5%。')
txt(38,164,'把每个场景在两端的结果放在一起',16,ink,True)
for j,row in enumerate([['配对结果','Isaac 成功','Isaac 失败','合计'],['PyBullet 成功','54','60','114'],['PyBullet 失败','11','75','86'],['合计','65','135','200']]):
 y=182+34*j;box(38,y,564,33,ink if not j else '#E7F3F2' if j==1 else '#F1F5F7')
 for k,s in enumerate(row):txt([51,318,472,585][k],y+22,s,12,'#FFFFFF' if not j else orange if s=='60' else ink,j in (0,3) or k==0,k>0)
txt(38,350,'57.0%',23,blue,True);txt(146,348,'总体表现保留多少？',14,ink,True)
txt(146,370,'65 ÷ 114。这里包括 11 个只在 Isaac 成功的场景。',11.5)
txt(38,411,'47.4%',23,teal,True);txt(146,409,'原本成功的场景，有多少仍然成功？',14,ink,True)
txt(146,431,'54 ÷ 114。原先能成功的场景中，还能完成的不到一半。',11.5)
box(38,451,564,1,'#CBDADF')
txt(38,485,'60 个原本成功、迁移后失败的场景',16,ink,True)
for j,(v,s) in enumerate([(21,'机械臂已经靠近，但没记录到两个夹指同时碰到针。'),(31,'两个夹指都碰到了针，但仿真器没有建立稳定的抓取连接。'),(8,'已经建立抓取连接，后续提升、移动或保持时仍然失败。')]):
 y=518+j*28;txt(39,y,f'{v} 个',13,orange,True);txt(108,y,s,11.5)
txt(38,605,'其中 52 个没能建立抓取连接。应优先检查接触和夹持时机，具体物理原因仍需验证。',11,muted)
box(38,631,564,123,'#EAF5F3')
txt(52,660,'用 Isaac 的示范数据适配后，有改善吗？',14,teal,True)
txt(52,690,'在同一批 30 个场景中，成功次数从 12 次增至 21 次，成功率从 40% 升到 70%。',11.5)
txt(52,714,'适配后多完成了 11 个场景，也失去了 2 个原本成功的场景，净增 9 次。',11.5)
txt(52,736,'这里只比较 30 个场景，不能把 70% 当成全部 200 个场景的直接迁移结果。',10.5,muted)
txt(38,780,'统计参考    随机抓针成功率下降 24.5 个百分点，配对抽样的 95% 置信区间为下降 17 至 32 个百分点。',10,muted)
foot('数据来源    evaluation_results/pairs.csv、lost.csv、recovery.csv 及逐回合实验记录')
import methods
methods.render(c,True)
c.save()
doc=fitz.open(path);assert len(doc)==3
from PIL import Image
im=Image.new('RGB',(1344,602),'white')
for j,p in enumerate(doc):
 pix=p.get_pixmap(matrix=fitz.Matrix(.7,.7));im.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(448*j,0))
im.save('reproducibility/brief_preview.png')
print('Verified',len(pairs),'pairs',len(doc),'pages')
