"""Plot micro F1 with 95% CI for every run, read from report/evidence/*.json."""
import json, os, pathlib, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BLUE='#257de0'; ORANGE='#f47230'; GRAY='#b8bec6'; TXT='#191919'; TXT2='#666666'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.edgecolor':'#d0d4d9','axes.labelcolor':TXT2,
 'xtick.color':TXT2,'ytick.color':TXT,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def finish(fig,ax,name,title,sub=None):
    ax.set_title(title,loc='left',fontsize=13.5,color=TXT,pad=22 if sub else 10,fontweight='bold')
    if sub: ax.text(0,1.02,sub,transform=ax.transAxes,fontsize=10,color=TXT2)
    ax.grid(axis='x',color='#eceef0'); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(f'{OUT}/{name}',facecolor='white'); plt.close(fig)

ROOT=pathlib.Path(__file__).resolve().parents[1]
P=str(ROOT)
OUT=str(ROOT/'report/figures')
os.makedirs(OUT,exist_ok=True)

ev=str(ROOT/'report/evidence')+'/'
runs=[('e0','E0  zero-shot'),('e1','E1  LoRA on LLM'),('e2','E2  + projector (FP32)'),('e3','E3  + LoRA on ViT  (r=16)'),('e4_rank_4','E4  rank 4'),('e4_rank_64','E4  rank 64')]
lab=[];f=[];lo=[];hi=[]
for k,l in runs:
    d=json.load(open(ev+k+'.json')); lab.append(l); f.append(d['micro']['f1']); ci=d['f1_ci95']; lo.append(d['micro']['f1']-ci[0]); hi.append(ci[1]-d['micro']['f1'])
fig,ax=plt.subplots(figsize=(8,3.9)); y=list(range(len(lab)))[::-1]
cols=[GRAY,BLUE,BLUE,BLUE,GRAY,GRAY]; cols[3]=BLUE
ax.barh(y,f,color=[GRAY,GRAY,GRAY,BLUE,GRAY,GRAY],height=.58,xerr=[lo,hi],error_kw=dict(ecolor='#55606b',lw=1.2,capsize=3))
for yi,v,h in zip(y,f,hi): ax.text(v+h+.008,yi,f'{v:.3f}',va='center',fontsize=10.5,color=TXT)
ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_xlim(0,.55); ax.set_xlabel('Micro F1 on 311 test images (bars: 95% CI)')
finish(fig,ax,'vlm_f1_by_experiment.png','Qwen3-VL-4B road damage: F1 by run','Each run trains one more block; E4 changes only the LoRA rank. Blue: chosen')

