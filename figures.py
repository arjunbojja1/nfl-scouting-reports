"""Step 4: make figures for the draft from results.json and the drafted-player table."""
import json, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=json.load(open(sys.argv[1])); OUT=sys.argv[2]
plt.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','Times New Roman','DejaVu Serif'],'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
GRAY='#9aa3ad'; BLUE='#2f5d8a'; ORANGE='#c0712b'
# Figure: AUC comparison
fig,ax=plt.subplots(figsize=(6.2,2.8))
labels=['Draft position +\nposition group','Report text\nonly','Both']
for j,(lab,key) in enumerate([('Started 2+ seasons','rq1_hit'),('Beat draft slot (AV)','rq1_beat_slot')]):
    vals=[R[key][k][0] for k in ['base','text','both']]; err=[R[key][k][1] for k in ['base','text','both']]
    x=np.arange(3)+j*0.38
    b=ax.bar(x,vals,0.36,yerr=err,color=[BLUE,ORANGE][j],label=lab,capsize=2)
    for xi,v in zip(x,vals): ax.text(xi,v+0.01,f'{v:.3f}',ha='center',fontsize=8)
ax.set_xticks(np.arange(3)+0.19); ax.set_xticklabels(labels); ax.set_ylim(0.4,0.95); ax.axhline(0.5,color=GRAY,lw=0.8,ls='--')
ax.set_ylabel('ROC AUC (5x5-fold CV)'); ax.legend(frameon=False,fontsize=8,loc='upper center',ncol=2,bbox_to_anchor=(0.5,1.12))
fig.tight_layout(); fig.savefig(f'{OUT}/fig_auc.pdf'); plt.close()
# Figure: weighted log-odds words (hit vs miss)
top=R['rq2_hit_top'][:12]; bot=R['rq2_hit_bottom'][:12]
words=[w for w,_ in top]+[w for w,_ in bot]; z=[v for _,v in top]+[v for _,v in bot]
o=np.argsort(z); words=[words[i] for i in o]; z=[z[i] for i in o]
fig,ax=plt.subplots(figsize=(6.2,4.2))
ax.barh(range(len(z)),z,color=[BLUE if v>0 else ORANGE for v in z])
ax.set_yticks(range(len(z))); ax.set_yticklabels(words,fontsize=8.5); ax.axvline(0,color='black',lw=0.6)
ax.set_xlabel('Weighted log-odds z-score')
ax.text(0.98,0.02,'more common\nfor hits',transform=ax.transAxes,ha='right',va='bottom',color=BLUE,fontsize=8.5)
ax.text(0.02,0.98,'more common\nfor misses',transform=ax.transAxes,ha='left',va='top',color=ORANGE,fontsize=8.5)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_logodds.pdf'); plt.close()
# Figure: topic shares by outcome
names=['Effort and flashes','Line play and blocking','Production and injuries','Ball-carrier skills','Draft projection',
       'Pass-rush development','Special teams and role','Starter outlook and character','Coverage','Box-score stats']
td=R['topic_hit_diff']; o=np.argsort([t[1]-t[2] for t in td])
fig,ax=plt.subplots(figsize=(6.2,3.6)); y=np.arange(10)
ax.barh(y+0.2,[td[i][1] for i in o],0.4,color=BLUE,label='Hit (started 2+ seasons)')
ax.barh(y-0.2,[td[i][2] for i in o],0.4,color=GRAY,label='Miss')
ax.set_yticks(y); ax.set_yticklabels([names[i]+(' *' if td[i][3]<0.01 else '') for i in o],fontsize=8.5)
ax.set_xlabel('Average topic share in report'); ax.legend(frameon=False,fontsize=8,loc='upper center',ncol=2,bbox_to_anchor=(0.4,1.1))
fig.tight_layout(); fig.savefig(f'{OUT}/fig_topics.pdf'); plt.close()
print('ok')
