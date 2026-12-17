"""Recreate only the two revised vector figures from documented pipeline / frozen aggregates."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True)
P=parser.parse_args().out.resolve(); P.mkdir(parents=True,exist_ok=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'axes.labelsize':9})
navy='#24445d'; teal='#087e80'; orange='#a95514'; blue='#28639a'; slate='#526675'
def arrow(ax,xy,xy2,*,dashed=False):
    ax.add_patch(FancyArrowPatch(xy,xy2,arrowstyle='-|>',mutation_scale=9.0,
                      lw=1.05,color=orange if dashed else navy,
                      linestyle=(0,(4,2)) if dashed else '-',shrinkA=2.2,shrinkB=2.2,zorder=1))
# Draw in physical-inch coordinates, so a 7.0 in IEEE double-column rendering has native 8–9 pt labels.
f=plt.figure(figsize=(7.10,3.05))
a=f.add_axes([0,0,1,1]);a.set(xlim=(0,7.10),ylim=(0,3.05));a.axis('off')
boxes={}
def box(key,x,y,w,h,txt,fill='#edf4f9',edge=navy):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.075',fc=fill,ec=edge,lw=.9,zorder=2)
    a.add_patch(p); t=a.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=8.15,linespacing=1.25,color='#1b2832',zorder=3)
    boxes[key]=(p,t)
def section(x,y,txt,c):a.text(x,y,txt,ha='left',va='center',weight='bold',fontsize=8.6,color=c)
section(.12,2.88,'ONLINE OBSERVATION AND FORECASTING',navy)
box('network',.12,1.94,.97,.60,'Monitored\nnetwork')
box('sensors',1.31,1.94,1.09,.60,'Passive sensors\n+ collector')
box('window',2.66,2.30,1.22,.45,'Window\nprocessing')
box('twin',2.66,1.73,1.22,.45,'Network twin\n(passive state)','#e7f2ef',teal)
box('snapshot',4.15,1.94,1.15,.60,'Shared snapshot\n+ eligibility','#e7f2ef',teal)
box('models',5.57,1.94,1.39,.60,'Model workers A/B\n(26 evaluated cells)','#e7f2ef',teal)
box('ledger',5.57,1.12,1.39,.52,'Durable prediction\nledger','#e7f2ef',teal)
arrow(a,(1.09,2.24),(1.31,2.24))
arrow(a,(2.40,2.40),(2.66,2.525))
arrow(a,(2.40,2.08),(2.66,1.955))
arrow(a,(3.88,2.525),(4.15,2.40))
arrow(a,(3.88,1.955),(4.15,2.08))
arrow(a,(5.30,2.24),(5.57,2.24))
arrow(a,(6.265,1.94),(6.265,1.64))
# Independent evidence track, no arrows connect it to predictor input.
section(.12,1.08,'INDEPENDENT EVALUATION',orange)
box('orchestrator',.12,.29,1.48,.53,'Experiment\norchestration','#fbf1e4',orange)
box('gt',1.96,.29,1.60,.53,'Independent\nground truth','#fbf1e4',orange)
box('evaluation',4.15,.29,2.81,.53,'Offline labeling and timing assessment','#fbf1e4',orange)
arrow(a,(1.60,.555),(1.96,.555),dashed=True)
arrow(a,(3.56,.555),(4.15,.555),dashed=True)
arrow(a,(6.265,1.12),(6.265,.82),dashed=True)
# Internal legend: direct interpretation at final size.
a.plot([.14,.42],[.115,.115],lw=1.1,color=navy)
a.text(.48,.115,'Observation / prediction',va='center',fontsize=7.6,color=navy)
a.plot([2.50,2.78],[.115,.115],lw=1.1,color=orange,ls=(0,(4,2)))
a.text(2.84,.115,'Independent evaluation evidence',va='center',fontsize=7.6,color=orange)
f.canvas.draw()
# Strict text-box containment and clearance checks in display coordinates.
for key,(p,t) in boxes.items():
    b=p.get_window_extent(f.canvas.get_renderer());r=t.get_window_extent(f.canvas.get_renderer())
    assert r.x0>b.x0+3 and r.x1<b.x1-3 and r.y0>b.y0+3 and r.y1<b.y1-3, (key,b,r)
f.savefig(P/'fig1_logical_architecture.pdf');plt.close(f)

# Paired operational outcomes, all 26 cells. No jitter / threshold adjustment.
rows=list(csv.DictReader((ROOT/'evidence/table_all_26_model_profile_results.csv').open()))
d={(r['profile'],r['model']):r for r in rows}
assert len(d)==26
pairs=[('Transformer','Telemetry Transformer','Dynamic-state Transformer'),('Random Forest','Random Forest','Random Forest + state'),('XGBoost','XGBoost','XGBoost + state'),('GRU','GRU','GRU + state'),('LSTM','LSTM','LSTM + state')]
controls=[('Static-context Transformer','Static-context Transformer'),('History-summary Transformer','History-summary Transformer'),('Schedule','Schedule comparator')]
labels=[p[0] for p in pairs]+[p[0] for p in controls]
def values(profile,model,key):
    return float(d[profile,model][key])*(100 if key=='episode_anticipation' else 1)
f,axes=plt.subplots(2,2,figsize=(7.1,4.35),sharex='col',sharey=True)
f.subplots_adjust(left=.275,right=.976,top=.88,bottom=.15,hspace=.34,wspace=.10)
for i,profile in enumerate(['Metadata','Restricted']):
 for j,(key,xlim,ticks) in enumerate([('episode_anticipation',(20,85),[20,40,60,80]),('benign_episodes_per_hour',(-13,395),[0,100,200,300])]):
    a=axes[i,j];a.set(xlim=xlim,xticks=ticks,ylim=(7.6,-.65),yticks=range(8),yticklabels=labels)
    a.spines[['top','right','left']].set_visible(False);a.tick_params(axis='y',length=0,labelsize=7.6);a.tick_params(axis='x',labelsize=8, length=3)
    a.grid(axis='x',color='#dce3e8',lw=.65);a.axhline(4.5,color='#aeb8bf',lw=.7,ls='--')
    for y,(_,base,state) in enumerate(pairs):
       x1,x2=[values(profile,m,key) for m in (base,state)]
       a.plot([x1,x2],[y,y],color='#9aa9b3',lw=1.6,zorder=2)
       a.scatter(x1,y,facecolor='white',edgecolor=blue,s=39,lw=1.2,zorder=3)
       a.scatter(x2,y,facecolor=teal,edgecolor=teal,s=24,zorder=4)
    for y,(_,m) in enumerate(controls,5):
       a.scatter(values(profile,m,key),y,marker='D',s=25,color=slate,zorder=4)
    if i==0:a.set_title(['Observable events anticipated (%)','Benign episodes per eligible hour'][j],fontsize=9.0,fontweight='bold',pad=8)
    if j==0:a.text(-.78,1.015,profile+' profile',transform=a.transAxes,ha='left',va='bottom',fontsize=8.5,fontweight='bold')
    if j==1:a.tick_params(labelleft=False)
handles=[Line2D([],[],marker='o',ls='',markerfacecolor='white',markeredgecolor=blue,label='Telemetry only'),Line2D([],[],marker='o',ls='',markerfacecolor=teal,markeredgecolor=teal,label='With dynamic state'),Line2D([],[],marker='D',ls='',color=slate,label='Separate control')]
f.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.56,.015),frameon=False,fontsize=8.3)
f.savefig(P/'fig5_tradeoff.pdf');plt.close(f)

