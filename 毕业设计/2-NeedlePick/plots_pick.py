"""Plots from actual training samples and fixed-layout validation."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from instrument import STAGES

COLOR={'ddpg':'#326f92','her':'#128367','oracle':'#7b5739'}
LABEL={'ddpg':'DDPG','her':'DDPG + HER','oracle':'Oracle'}
SHORT=('Approach','Aligned','Closed + both','Fixed grasp','Lift >5 mm','Native any','Grasp + goal','Final hold')


def save(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(Path('figures')/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def curves(runs,valid,baseline):
    fig,axes=plt.subplots(2,2,figsize=(10.5,7.0),layout='constrained')
    for group,(_,episodes,_) in runs.items():
        x=[r['step'] for r in episodes]
        for panel,metric in ((axes[0,0],'episode_return'),(axes[0,1],'closest_grasp_mm')):
            smooth=np.convolve([r[metric] for r in episodes],np.ones(20)/20,mode='valid')
            panel.plot(x[19:],smooth,color=COLOR[group],label=LABEL[group])
        for panel,key in ((axes[1,0],'final_native'),(axes[1,1],'stable')):
            results=valid[group]
            values=[baseline['initial']['final_native'] if key=='final_native' else baseline['initial']['stage_counts'][key]]
            values += [r['final_native'] if key=='final_native' else r['stage_counts'][key] for r in results.values()]
            panel.plot([0]+list(results),np.array(values)/30*100,marker='o',alpha=.8,label=LABEL[group],color=COLOR[group])
    titles=('Training original-goal return','Training closest approach','Validation endpoint success','Validation final grasp + goal hold')
    ylabels=('20-episode mean return','20-episode mean distance (mm)','30 repeated episodes (%)','30 repeated episodes (%)')
    for panel,title,ylabel in zip(axes.flat,titles,ylabels):
        panel.set(xlabel='Training environment steps',title=title,ylabel=ylabel)
        panel.grid(alpha=.22)
        panel.legend()
    axes[1,0].set_ylim(-4,104)
    axes[1,1].set_ylim(-4,104)
    save(fig,'learning_and_validation')

    subset=[('DDPG',runs['ddpg'][1]),('DDPG + HER',runs['her'][1])]
    fig,ax=plt.subplots(2,4,figsize=(13.8,6.3),layout='constrained',sharex=True,sharey=True)
    for axis,k,short in zip(ax.flat,STAGES,SHORT):
        for (name,rows),color in zip(subset,[COLOR['ddpg'],COLOR['her']]):
            values=np.array([row['stages'][k] for row in rows],dtype=float)
            t=np.convolve(values,np.full(20,1/20),mode='valid')
            axis.plot([row['step'] for row in rows[19:]],t*100,label=name,color=color)
        axis.set_title(short,fontsize=10)
        axis.grid(alpha=.2)
    ax[0,0].legend(fontsize=8)
    fig.supxlabel('Training environment steps')
    fig.supylabel('Rolling 20-episode fraction (%)')
    save(fig,'training_stages')

    panels=[('Random',baseline['random']),('Oracle',baseline['oracle']),('Initial Actor',baseline['initial'])]
    panels.extend((f'{LABEL[k]}\n{step:,}',v) for k in ('ddpg','her') for step,v in valid[k].items())
    matrix=np.array([[result['stage_counts'][stage] for stage in STAGES] for _,result in panels])
    fig,ax=plt.subplots(figsize=(11.6,5.3),layout='constrained')
    im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=30,cmap='YlGnBu')
    ax.set(xticks=np.arange(len(SHORT)),xticklabels=SHORT,yticks=np.arange(len(panels)),
           yticklabels=[label.replace('\n',' · ') for label,_ in panels],title='Stage completion in 30 fixed-layout repetitions')
    for i,j in np.ndindex(matrix.shape):
        ax.text(j,i,f'{matrix[i,j]}',ha='center',va='center',color='white' if matrix[i,j]>=19 else '#13252f',fontsize=9)
    fig.colorbar(im,ax=ax,label='Episodes out of 30')
    save(fig,'validation_stage_completion')


def representative(rows):
    fig,axes=plt.subplots(1,3,figsize=(12.0,4.1),layout='constrained')
    for group,row in rows.items():
        init=row['layout']
        trace=row['trace']
        target=np.array(init['desired_goal'])
        tip=(np.asarray([r['tip_world'] for r in trace])-target)*200
        needle=(np.asarray([r['waypoint_world'] for r in trace])-target)*200
        color=COLOR[group]
        axes[0].plot(tip[:,0],tip[:,1],color=color,label=LABEL[group]+' tip')
        axes[0].plot(needle[:,0],needle[:,1],color=color,linestyle=':',label=LABEL[group]+' needle mark')
        axes[1].plot([r['step'] for r in trace],tip[:,2],color=color,label=LABEL[group]+' tip')
        axes[1].plot([r['step'] for r in trace],needle[:,2],color=color,linestyle=':')
        axes[2].plot([r['step'] for r in trace],[r['goal_mm'] for r in trace],color=color,label=LABEL[group])
    axes[0].scatter(0,0,marker='+',c='black',label='Target')
    axes[0].set(xlabel='X to target (mm)',ylabel='Y to target (mm)',title='XY paths')
    axes[0].set_aspect('equal',adjustable='datalim')
    axes[1].axhline(0,color='#555555',linestyle=':',label='Target height')
    axes[1].set(xlabel='Control step',ylabel='Z to target (mm)',title='Tip (solid) and needle mark (dotted)')
    axes[2].axhline(5,color='#555555',linestyle=':',label='Native 5 mm threshold')
    axes[2].set(xlabel='Control step',ylabel='Needle target error (mm)',title='Original-goal distance')
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    save(fig,'representative_needle_and_tip')
