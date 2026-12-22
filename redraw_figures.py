"""Regenerate all four manuscript figures from the frozen schematic and CSV evidence.

Usage: python redraw_figures.py --out OUTPUT_DIRECTORY
The output directory must not already exist. Archived PDFs are not overwritten.
PDF metadata and rendering details may differ from the canonical archived assets.
No confidence intervals, adjusted p-values, models or experiments are recomputed.
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import csv
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
out = parser.parse_args().out.resolve()
out.mkdir(parents=True, exist_ok=False)
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5,
    'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans',
    'savefig.facecolor': 'white', 'axes.unicode_minus': False,
})
NAVY='#24445d'; TEAL='#087e80'; ORANGE='#a95514'; SLATE='#526675'
BLUE_FILL='#edf4f9'; TEAL_FILL='#e7f2ef'; ORANGE_FILL='#fbf1e4'
INK='#1b2832'

def canvas(w,h):
    fig=plt.figure(figsize=(w,h))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,w),ylim=(0,h))
    ax.axis('off')
    return fig,ax

def arrow(ax,start,end,kind='online',shrink=2.2):
    styles={'online':(NAVY,'-'),'evaluation':(ORANGE,(0,(4,2))),
            'workload':(SLATE,(0,(1,2.1)))}
    color,ls=styles[kind]
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=9.0,
                      lw=1.1,color=color,linestyle=ls,
                      shrinkA=shrink,shrinkB=shrink,zorder=1))

def title(ax,x,y,t,c):
    ax.text(x,y,t,ha='left',va='center',weight='bold',fontsize=8.6,color=c)

def box(ax,key,x,y,w,h,t,fill=BLUE_FILL,edge=NAVY,fontsize=8.05):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.075',
                     fc=fill,ec=edge,lw=.9,zorder=2)
    ax.add_patch(p)
    txt=ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fontsize,
                linespacing=1.25,color=INK,zorder=3)
    boxes[key]=(p,txt)
    return p,txt

def validate_boxes(fig,boxes):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for key,(p,t) in boxes.items():
        b=p.get_window_extent(renderer); r=t.get_window_extent(renderer)
        assert r.x0>b.x0+3 and r.x1<b.x1-3 and r.y0>b.y0+3 and r.y1<b.y1-3, (key,b,r)

# FIGURE 1. The dotted workload path is distinct from the independent
# evaluation evidence and does not provide predictive model inputs.
f,a=canvas(7.10,3.38)
boxes={}
title(a,.12,3.23,'ONLINE OBSERVATION AND FORECASTING',NAVY)
box(a,'network',.12,2.10,.97,.72,'Monitored\nnetwork')
# The readiness gate defines the observation boundary, not the label mask.
sensor_patch,sensor_text=box(a,'sensors',1.31,2.01,1.10,.90,'Passive sensors\n+ collector')
sensor_text.set_y(2.64)
# A separate compartment distinguishes the observation boundary from acquisition.
a.plot([1.40,2.32],[2.39,2.39],color=NAVY,alpha=.50,lw=.65,zorder=2.5)
gate=a.text(1.86,2.195,'Readiness gate',ha='center',va='center',
            fontsize=7.95,color=INK,zorder=3)
boxes['readiness']=(sensor_patch,gate)
box(a,'window',2.66,2.66,1.30,.45,'Window\nprocessing')
box(a,'twin',2.66,1.78,1.30,.69,'Network Digital Twin\n(passively updated\ndynamic state)',TEAL_FILL,TEAL)
box(a,'snapshot',4.18,2.02,1.22,.88,'Shared snapshot\n+ common eligibility\n(state validity)',TEAL_FILL,TEAL,7.8)
# Annotation of the logical timing boundary, not an added software component.
a.text(4.79,3.075,r'Scheduled cutoff $c_k$',ha='center',va='center',fontsize=8.0,color=TEAL)
a.plot([4.79,4.79],[2.94,2.90],color=TEAL,lw=.8)
box(a,'models',5.64,2.01,1.32,.90,'Model workers A/B\n(26 evaluated cells)',TEAL_FILL,TEAL)
box(a,'ledger',5.64,1.19,1.32,.56,'Durable prediction\nledger',TEAL_FILL,TEAL)
arrow(a,(1.09,2.46),(1.31,2.46))
arrow(a,(2.41,2.62),(2.66,2.885))
arrow(a,(2.41,2.18),(2.66,2.125))
arrow(a,(3.96,2.885),(4.18,2.65))
arrow(a,(3.96,2.125),(4.18,2.25))
arrow(a,(5.40,2.46),(5.64,2.46))
arrow(a,(6.30,2.01),(6.30,1.75))

# Shared lower region: orchestration controls the experimental workload;
# only the ground-truth branch feeds offline assessment.
title(a,1.96,1.03,'INDEPENDENT EVALUATION',ORANGE)
box(a,'orchestrator',.12,.28,1.48,.55,'Experiment\norchestration',ORANGE_FILL,ORANGE)
box(a,'gt',1.96,.28,1.60,.55,'Independent\nground truth',ORANGE_FILL,ORANGE)
box(a,'eval',4.18,.28,2.78,.55,'Offline labeling and timing assessment',ORANGE_FILL,ORANGE)
arrow(a,(1.60,.555),(1.96,.555),'evaluation')
arrow(a,(3.56,.555),(4.18,.555),'evaluation')
arrow(a,(6.30,1.19),(6.30,.83),'evaluation')
arrow(a,(.605,.83),(.605,2.10),'workload')
a.text(.735,1.63,'Benign / attack\nworkload',ha='left',va='center',fontsize=7.6,color=SLATE,linespacing=1.15)

# Legend at lower edge.
for x,kind,word in [
    (.14,'online','Observation / prediction'),
    (2.43,'workload','Experimental workload'),
    (4.61,'evaluation','Independent evaluation evidence')
]:
    styles={'online':(NAVY,'-'),'evaluation':(ORANGE,(0,(4,2))),
            'workload':(SLATE,(0,(1,2.1)))}
    c,ls=styles[kind]
    a.plot([x,x+.29],[.105,.105],lw=1.1,color=c,ls=ls)
    a.text(x+.35,.105,word,va='center',fontsize=7.3,color=c)

validate_boxes(f,boxes)
f.savefig(out/'fig1_logical_architecture.pdf',metadata={'Title':'Logical architecture of the evaluated pipeline'})
plt.close(f)

# FIGURE 2. Primary temporal contract.
# Positions are illustrative; time axis geometry uses five seconds each side.
# Both shaded boundary bands represent the fixed label ambiguity tolerance.
f,a=canvas(7.10,1.95)
x0=.48; scale=.615; y=.99; h=.30
def x(t): return x0+(t+5)*scale
start=x(-5); cutoff=x(0); end=x(5)
a.add_patch(Rectangle((start,y),5*scale,h,fc='#e9f2f8',ec='none'))
a.add_patch(Rectangle((cutoff,y),5*scale,h,fc='#eaf3ec',ec='none'))
for t in range(-5,1):
    a.plot([x(t),x(t)],[y,y+h],color=NAVY,lw=.8,zorder=2)
a.plot([start,end],[y,y],color=NAVY,lw=.9,zorder=2)
a.plot([start,end],[y+h,y+h],color=NAVY,lw=.9,zorder=2)
# Label ambiguity bands extend equally to either side of each boundary.
for t in (0,5):
    a.add_patch(Rectangle((x(t-.25),y-.025),.5*scale,h+.05,
                          fc='#e6b781',ec='none',alpha=.47,zorder=3))
    a.plot([x(t),x(t)],[y-.055,y+h+.055],color=NAVY,lw=.85,zorder=4)
a.plot([start,start],[y-.055,y+h+.055],color=NAVY,lw=.85,zorder=4)
a.text((start+cutoff)/2,y+h+.10,'Five-second history',ha='center',va='bottom',fontsize=9.1,color=INK)
a.text((cutoff+end)/2,y+h+.10,'Five-second forecast horizon',ha='center',va='bottom',fontsize=9.1,color=INK)
a.text((start+cutoff)/2,y+h+.34,'Five 1-s bins',ha='center',va='bottom',fontsize=8.0,color=SLATE)
a.text((cutoff+end)/2,y+h+.34,r'Label-ambiguity bands: $\pm 0.25$ s',ha='center',va='bottom',fontsize=8.0,color=ORANGE)
for pos,label in [(-5,r'$c_k-T_h$'),(0,r'$c_k$'),(5,r'$c_k+H$')]:
    a.text(x(pos),y-.17,label,ha='center',va='top',fontsize=9.5,color=INK)
# The example commit falls before the example event. No measurements implied.
d=x(.90); e=x(3.55)
for xx,label in [(d,r'Commit $d_k$'),(e,r'Event $t_j$')]:
    a.plot([xx,xx],[y+.17,.40],color=ORANGE,lw=1.1,ls=(0,(4,2)))
    a.text(xx,.32,label,ha='center',va='top',fontsize=9.0,color=ORANGE)
a.add_patch(FancyArrowPatch((d,.47),(e,.47),arrowstyle='<->',mutation_scale=9.4,
                           lw=1.0,color=ORANGE,shrinkA=1.5,shrinkB=1.5))
a.text((d+e)/2,.565,r'$L_{jk}=t_j-d_k$',ha='center',va='bottom',fontsize=9.5,color=ORANGE)
f.canvas.draw()
f.savefig(out/'fig2_time_contract.pdf',metadata={'Title':'Schematic temporal contract for the primary task'})
plt.close(f)


# FIGURE 3. Frozen paired AUPRC differences and nominal intervals.
# Historical filename retained to match the manuscript.
ROOT = Path(__file__).resolve().parent
PRIMARY = [
    ('Static-context Transformer', 'Telemetry Transformer', 'Static T − Telemetry T'),
    ('History-summary Transformer', 'Telemetry Transformer', 'History T − Telemetry T'),
    ('Dynamic-state Transformer', 'Telemetry Transformer', 'Dynamic T − Telemetry T'),
    ('Dynamic-state Transformer', 'Static-context Transformer', 'Dynamic T − Static T'),
    ('Dynamic-state Transformer', 'History-summary Transformer', 'Dynamic T − History T'),
    ('Dynamic-state Transformer', 'Random Forest', 'Dynamic T − RF'),
    ('Dynamic-state Transformer', 'XGBoost', 'Dynamic T − XGB'),
    ('Dynamic-state Transformer', 'GRU', 'Dynamic T − GRU'),
    ('Dynamic-state Transformer', 'LSTM', 'Dynamic T − LSTM'),
]
SECONDARY = [(m + ' + state', m, f'{s} + state − {s}')
             for m, s in [('Random Forest', 'RF'), ('XGBoost', 'XGB'),
                          ('GRU', 'GRU'), ('LSTM', 'LSTM')]]
PROFILES = [('Metadata', '#0072B2', -.13), ('Restricted', '#D55E00', .13)]


def draw_paired_auprc(csv_path, output):
    with csv_path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    families = [('Primary', PRIMARY), ('Secondary confirmatory', SECONDARY)]
    expected = {(fam, a, b, p) for fam, pairs in families for a, b, _ in pairs
                for p, _, _ in PROFILES}
    selected = [r for r in rows if r['family'] in {f for f, _ in families}]
    by_key = {(r['family'], r['model_a'], r['model_b'], r['profile']): r
              for r in selected}
    assert len(selected) == len(by_key) == len(expected) == 26
    assert set(by_key) == expected
    plt.rcdefaults()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.3,
                         'pdf.fonttype': 42, 'axes.titlesize': 9.2,
                         'axes.labelsize': 9.0, 'xtick.labelsize': 8.2,
                         'ytick.labelsize': 8.2})
    fig = plt.figure(figsize=(7.22, 3.78))
    axes = [fig.add_axes([.215, .20, .321, .74]),
            fig.add_axes([.741, .20, .231, .74])]
    sig = []
    per_family = {f: [] for f, _ in families}
    for ax, (family, pairs), title in zip(
            axes, families, ['(a) Transformer contrasts', '(b) Within-family augmentation']):
        ax.set(xlim=(-.07, .09), xticks=[-.05, 0, .05],
               ylim=(len(pairs)-.5, -.5), yticks=range(len(pairs)),
               yticklabels=[label for _, _, label in pairs],
               xlabel='Difference in AUPRC', title=title)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['bottom', 'left']].set_linewidth(.6)
        ax.tick_params(length=3.0, width=.6)
        ax.grid(axis='x', color='#e5e5e5', lw=.55)
        ax.axvline(0, color='#666666', linestyle='--', lw=.7, zorder=1)
        for y, (a, b, _) in enumerate(pairs):
            for profile, color, offset in PROFILES:
                r = by_key[(family, a, b, profile)]
                delta, lo, hi, p = (float(r[k]) for k in ('diff', 'ci95_lo', 'ci95_hi', 'p_holm'))
                assert lo <= delta <= hi and 0 <= p <= 1
                sig.append(p < .05)
                per_family[family].append(p < .05)
                ax.errorbar(delta, y + offset, xerr=[[delta-lo], [hi-delta]],
                            fmt='o', color=color, markerfacecolor=color if p < .05 else 'white',
                            markeredgecolor=color, markeredgewidth=.9, markersize=4.2,
                            capsize=2, capthick=.8, elinewidth=.9, zorder=3)
    handles = [
        Line2D([], [], marker='o', ls='', color=color, markersize=5.6, label=profile)
        for profile, color, _ in PROFILES
    ] + [Line2D([], [], marker='o', ls='', color='#333333', markerfacecolor='white',
                markersize=5.6, label='Holm p ≥ 0.05')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.50, .006),
               ncol=3, frameon=False, fontsize=8.3, columnspacing=2.1)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={'Title': 'Paired AUPRC contrasts'})
    plt.close(fig)
    for family, flags in per_family.items():
        print(f'{family}: {sum(flags)}/{len(flags)} significant.')
    print(f'Figure 3: {len(sig)} paired contrasts, {sum(sig)} significant, {len(sig)-sum(sig)} non-significant.')


draw_paired_auprc(ROOT/'evidence/table_all_38_paired_contrasts.csv',
                  out/'fig4_paired_auprc.pdf')


# FIGURE 4. Operational trade-offs (historical filename retained).
# Preserve the original operational trade-off rendering settings.
plt.rcdefaults()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'axes.labelsize':9})
ROOT=Path(__file__).resolve().parent
P=out
blue="#28639a"; teal="#087e80"; slate="#526675"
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
