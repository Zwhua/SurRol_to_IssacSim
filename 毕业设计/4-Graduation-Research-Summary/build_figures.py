"""Package measured figures and draw architecture diagrams from the documented interfaces."""
from pathlib import Path
import json
import re
from shutil import copy2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker

out=Path(__file__).resolve().parent
root=out.parent
figures=out/'figures'
files={
 '04_reach_learning':'1B-Final/figures/learning_by_seed.pdf',
 '05_reach_formal_success':'1B-Final/figures/test_success_comparison.pdf',
 '06_fixed_method_comparison':'2C-NeedlePick-Demo/figures/phase_comparison.pdf',
 '07_fixed_formal_success':'2-Final/figures/formal_success_comparison.pdf',
 '08_fixed_checkpoint_regression':'2D-Checkpoint/figures/historical_72413_trajectories.pdf',
 '09_org_waypoint_comparison':'3A-RandomLayout/figures/waypoint_comparison.pdf',
 '10_random_grasp_learning':'3C-RandomLayout-Extension/figures/learning_curve_0_to_30000.pdf',
 '11_sealed_stage_completion':'3D-Final-Evaluation/figures/stage_completion.pdf',
 '12_sealed_success':'3D-Final-Evaluation/figures/complete_success_comparison.pdf',
 '13_sealed_final_error':'3D-Final-Evaluation/figures/final_error_distribution.pdf',
 '14_sealed_layouts':'3D-Final-Evaluation/figures/needle_pose_and_success.pdf',
}
for name,src in files.items():copy2(root/src,figures/(name+'.pdf'))
cjk_font = Path('/mnt/c/Windows/Fonts/simhei.ttf')
fp = (font_manager.FontProperties(fname=cjk_font) if cjk_font.is_file()
      else font_manager.FontProperties(family='Droid Sans Fallback'))
latin=font_manager.FontProperties(family='DejaVu Sans')
plt.rcParams['pdf.fonttype']=42

def label(ax, x, y, value, fontsize, framed=False):
    lines = []
    for line in value.splitlines():
        segments = [
            TextArea(segment, textprops=dict(fontproperties=latin if segment.isascii() else fp,
                                             fontsize=fontsize, color='#17354b'))
            for segment in re.findall(r'[\x00-\x7f]+|[^\x00-\x7f]+', line)
        ]
        lines.append(HPacker(children=segments, align='baseline', pad=0, sep=0))
    box = VPacker(children=lines, align='center', pad=0, sep=4)
    ax.add_artist(AnnotationBbox(box, (x, y), frameon=framed, pad=.35,
                                 bboxprops=dict(boxstyle='round,pad=.35', fc='#eaf4f4',
                                                ec='#57919a', lw=1)))

def diagram(name,title,boxes,arrows):
    fig,ax=plt.subplots(figsize=(10.8,4.1),layout='constrained')
    ax.set(xlim=(0,10),ylim=(0,4))
    ax.axis('off')
    label(ax,5,3.75,title,17)
    for a,b in arrows:
        x,y,*_=boxes[a]
        tx,ty,*_=boxes[b]
        if y==ty:
            sign=1 if tx>x else -1
            start,end=(x+sign*1.05,y),(tx-sign*1.05,ty)
        elif x==tx:
            sign=1 if ty>y else -1
            start,end=(x,y+sign*.34),(tx,ty-sign*.34)
        else:
            start,end=(x,y-.34),(tx,ty+.34)
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='-|>',lw=1.2,color='#57838e'))
    for x,y,value in boxes:
        label(ax,x,y,value,11,framed=True)
    for ext in ('pdf','png'):fig.savefig(figures/f'{name}.{ext}',dpi=220)
    plt.close(fig)

diagram('01_surrol_architecture','SurRoL 状态仿真与实验接口',
 [(1.25,2.65,'机器人模型\nPSM 器械及 ECM 相机'),(3.75,2.65,'PyBullet 仿真\n运动学、碰撞与接触'),
  (6.25,2.65,'Gym 任务环境\n初始化、观测、奖励'),(8.75,2.65,'控制策略\nOracle 或学习 Actor'),
  (3.75,1.1,'场景及物理资产\n针、托盘、目标'),(6.25,1.1,'独立评价与轨迹\n接触、约束与保持')],
 [(0,1),(1,2),(2,3),(4,1),(2,5)])
diagram('02_rl_simulation_interaction','真实交互、训练更新与冻结推理',
 [(1.25,2.65,'Actor 输出动作\n训练时加入探索'),(3.75,2.65,'仿真环境执行动作\n推进物理状态'),
  (6.25,2.65,'记录真实转移\n观测、目标、奖励'),(8.75,2.65,'回放采样\n更新 Actor 与 Critic'),
  (8.75,1.1,'归档检查点\n权重及归一化'),(6.25,1.1,'冻结独立推理\n同布局比较与计分')],
 [(0,1),(1,2),(2,3),(3,4),(4,5)])
diagram('03_method_relationship','本项目复用的四种学习设置',
 [(1.3,2.70,'DDPG\n在线回放与 Q 目标'),(3.85,2.70,'DDPG+HER\n回合未来目标重标记'),
  (1.3,1.05,'BC-only\n依据示范拟合动作'),(3.85,1.05,'专家示范\n带动作的 Oracle 轨迹'),
  (7.35,1.05,'DDPGBC\n混合池、示范池与 Q 筛选 BC')],
 [(0,1),(1,4),(3,4),(3,2)])

data=json.loads((root/'3D-Final-Evaluation/evaluation/results.json').read_text())
failures={k:v for k,v in data['stats']['trained']['failures'].items() if k!='完整成功'}
assert sum(failures.values())==50
order=sorted(failures,key=failures.get)
fig,ax=plt.subplots(figsize=(8.8,4.7),layout='constrained')
bars=ax.barh(range(len(order)),[failures[k] for k in order],color='#618f9a')
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order,fontproperties=fp)
ax.set_title('封存测试失败阶段（五十个失败布局）',fontproperties=fp)
ax.set_xlabel('布局数（终测共一百个布局）',fontproperties=fp)
ax.set_xlim(0,max(failures.values())+3)
ax.bar_label(bars,labels=[str(failures[k]) for k in order],padding=4)
ax.grid(axis='x',alpha=.15)
fig.savefig(figures/'15_sealed_failure_stages.pdf')
fig.savefig(figures/'15_sealed_failure_stages.png',dpi=220)
plt.close(fig)
