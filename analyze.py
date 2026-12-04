"""Step 2: descriptive stats, prediction models (TF-IDF), weighted log-odds, and LDA topics.
Usage: python analyze.py reports.csv results.json"""
import pandas as pd, numpy as np, json, sys, warnings
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.decomposition import LatentDirichletAllocation
from scipy.stats import spearmanr, ttest_ind
R={}
m=pd.read_csv(sys.argv[1]); OUT=sys.argv[2]
d=m[m.drafted].copy()
d['seasons_started']=d.seasons_started.fillna(0); d['w_av']=d.w_av.fillna(0)
d['hit']=(d.seasons_started>=2).astype(int)
d['logpick']=np.log(d.overall)
# slot-adjusted label: residual of w_av on log pick + draft-year effects
X=pd.get_dummies(d[['logpick','draft_year']].astype({'draft_year':str}),drop_first=True).astype(float)
lr=LinearRegression().fit(X,d.w_av); d['av_resid']=d.w_av-lr.predict(X); d['beat_slot']=(d.av_resid>0).astype(int)
# names/teams to drop from vocab: player surnames reduce leakage noise
names=set(w.lower() for n in m.player_name for w in str(n).replace('.',' ').split())
stop=list(ENGLISH_STOP_WORDS|names)
# ---------- descriptives
R['n_reports']=len(m); R['n_byline']=int(m.author.notna().sum()); R['authors']=m.author.value_counts().to_dict(); R['n_drafted']=int(m.drafted.sum()); R['n_undrafted']=int((~m.drafted).sum())
R['words_mean']=round(m.n_words.mean(),1); R['words_median']=int(m.n_words.median()); R['total_words']=int(m.n_words.sum())
R['by_year']=m.groupby('draft_year').agg(reports=('text','size'),drafted=('drafted','sum'),words=('n_words','mean')).round(1).reset_index().to_dict('records')
R['by_pos']=d.groupby('pos_group').agg(n=('hit','size'),hit_rate=('hit','mean'),avg_pick=('overall','mean')).round(2).reset_index().to_dict('records')
R['hit_rate']=round(d.hit.mean(),3); R['beat_slot_rate']=round(d.beat_slot.mean(),3)
R['hit_by_round']=d.groupby('round').hit.mean().round(3).to_dict()
# ---------- RQ1a: does text predict draft position?
vec=lambda: TfidfVectorizer(stop_words=stop,min_df=5,max_df=0.5,ngram_range=(1,2),sublinear_tf=True)
kf=KFold(5,shuffle=True,random_state=0)
Xt=vec().fit_transform(d.text)
pred=np.zeros(len(d))
for tr,te in kf.split(Xt):
    v=vec().fit(d.text.iloc[tr]); r=Ridge(alpha=1.0).fit(v.transform(d.text.iloc[tr]),d.logpick.iloc[tr]); pred[te]=r.predict(v.transform(d.text.iloc[te]))
R['rq1_text_spearman_pick']=round(spearmanr(pred,d.overall).correlation,3)
g=d.dropna(subset=['grade']); R['rq1_espn_grade_spearman_pick']=round(spearmanr(g.grade,g.overall).correlation,3); R['n_with_grade']=len(g)
# drafted vs undrafted
allm=m.copy(); allm['y']=allm.drafted.astype(int); skf=StratifiedKFold(5,shuffle=True,random_state=0); pp=np.zeros(len(allm))
for tr,te in skf.split(allm,allm.y):
    v=vec().fit(allm.text.iloc[tr]); c=LogisticRegression(C=2,max_iter=2000).fit(v.transform(allm.text.iloc[tr]),allm.y.iloc[tr]); pp[te]=c.predict_proba(v.transform(allm.text.iloc[te]))[:,1]
R['rq1_drafted_auc']=round(roc_auc_score(allm.y,pp),3)
# ---------- RQ1b: career outcome, baseline vs baseline+text
pos=pd.get_dummies(d.pos_group,drop_first=True).astype(float)
base=pd.concat([d[['logpick']],pos],axis=1).values
def evaluate(label,seeds=(0,1,2,3,4)):
    y=d[label].values; out={'base':[], 'text':[], 'both':[], 'f1_base':[], 'f1_both':[], 'acc_base':[], 'acc_both':[]}
    for s in seeds:
        sk=StratifiedKFold(5,shuffle=True,random_state=s); pb=np.zeros(len(d)); pt=np.zeros(len(d)); pc=np.zeros(len(d))
        for tr,te in sk.split(base,y):
            v=vec().fit(d.text.iloc[tr]); Ttr=v.transform(d.text.iloc[tr]); Tte=v.transform(d.text.iloc[te])
            tc=LogisticRegression(C=1,max_iter=3000,class_weight='balanced')
            oof=cross_val_predict(tc,Ttr,y[tr],cv=StratifiedKFold(5,shuffle=True,random_state=99),method='decision_function')
            tc.fit(Ttr,y[tr]); tte=tc.decision_function(Tte); pt[te]=tte
            b=LogisticRegression(max_iter=2000,class_weight='balanced').fit(base[tr],y[tr]); pb[te]=b.predict_proba(base[te])[:,1]
            cb=LogisticRegression(max_iter=2000,class_weight='balanced').fit(np.c_[base[tr],oof],y[tr]); pc[te]=cb.predict_proba(np.c_[base[te],tte])[:,1]
        out['base'].append(roc_auc_score(y,pb)); out['text'].append(roc_auc_score(y,pt)); out['both'].append(roc_auc_score(y,pc))
        out['f1_base'].append(f1_score(y,pb>.5)); out['f1_both'].append(f1_score(y,pc>.5)); out['acc_base'].append(accuracy_score(y,pb>.5)); out['acc_both'].append(accuracy_score(y,pc>.5))
    return {k:[round(np.mean(v),3),round(np.std(v),3)] for k,v in out.items()}
R['rq1_hit']=evaluate('hit'); R['rq1_beat_slot']=evaluate('beat_slot')
# per position AUC gain (hit)
y=d.hit.values; sk=StratifiedKFold(5,shuffle=True,random_state=0); pb=np.zeros(len(d)); pc=np.zeros(len(d))
for tr,te in sk.split(base,y):
    v=vec().fit(d.text.iloc[tr]); Ttr=v.transform(d.text.iloc[tr]); Tte=v.transform(d.text.iloc[te])
    tc=LogisticRegression(C=1,max_iter=3000,class_weight='balanced'); oof=cross_val_predict(tc,Ttr,y[tr],cv=5,method='decision_function'); tc.fit(Ttr,y[tr])
    pb[te]=LogisticRegression(max_iter=2000,class_weight='balanced').fit(base[tr],y[tr]).predict_proba(base[te])[:,1]
    pc[te]=LogisticRegression(max_iter=2000,class_weight='balanced').fit(np.c_[base[tr],oof],y[tr]).predict_proba(np.c_[base[te],tc.decision_function(Tte)])[:,1]
R['rq3_pos_auc']={}
for gname,gd in d.groupby('pos_group'):
    idx=d.index.get_indexer(gd.index)
    if len(gd)>=60 and 0<gd.hit.mean()<1: R['rq3_pos_auc'][gname]=[len(gd),round(roc_auc_score(y[idx],pb[idx]),3),round(roc_auc_score(y[idx],pc[idx]),3)]
# ---------- RQ2: weighted log-odds with informative Dirichlet prior (Monroe et al. 2008)
cv=CountVectorizer(stop_words=stop,min_df=10,token_pattern=r"(?u)\b[a-z][a-z\-]*[a-z]\b",lowercase=True)
C=cv.fit_transform(d.text); vocab=np.array(cv.get_feature_names_out())
def logodds(mask):
    yi=np.asarray(C[mask].sum(0)).ravel(); yj=np.asarray(C[~mask].sum(0)).ravel(); a=np.asarray(C.sum(0)).ravel(); a0=a.sum(); ni=yi.sum(); nj=yj.sum()
    delta=np.log((yi+a)/(ni+a0-yi-a))-np.log((yj+a)/(nj+a0-yj-a)); var=1/(yi+a)+1/(yj+a); return delta/np.sqrt(var)
for lab in ['hit','beat_slot']:
    z=logodds(d[lab].values==1); o=np.argsort(z)
    R[f'rq2_{lab}_top']=[(vocab[i],round(z[i],2)) for i in o[::-1][:15]]; R[f'rq2_{lab}_bottom']=[(vocab[i],round(z[i],2)) for i in o[:15]]
# ---------- topics
cv2=CountVectorizer(stop_words=stop,min_df=10,max_df=0.4,token_pattern=r"(?u)\b[a-z][a-z\-]*[a-z]\b")
C2=cv2.fit_transform(m.text); v2=np.array(cv2.get_feature_names_out())
lda=LatentDirichletAllocation(n_components=10,random_state=0,learning_method='batch',max_iter=50).fit(C2)
theta=lda.transform(C2); R['topics']=[list(v2[np.argsort(-comp)[:10]]) for comp in lda.components_]
mt=pd.DataFrame(theta,index=m.index); dd=mt.loc[d.index]
R['topic_hit_diff']=[]
for k in range(10):
    a=dd[k][d.hit==1]; b=dd[k][d.hit==0]; t=ttest_ind(a,b)
    a2=dd[k][d.beat_slot==1]; b2=dd[k][d.beat_slot==0]; t2=ttest_ind(a2,b2)
    R['topic_hit_diff'].append([k,round(a.mean(),3),round(b.mean(),3),round(t.pvalue,4),round(a2.mean()-b2.mean(),3),round(t2.pvalue,4)])
R['topic_pos_top']={g:int(np.argmax(mt.loc[m[m.pos_group==g].index].mean().values)) for g in ['QB','RB','WR','TE','OL','DL','LB','DB']}
json.dump(R,open(OUT,'w'),indent=1,default=str)
d.to_csv(OUT.replace('.json','_drafted.csv'),index=False); mt.to_csv(OUT.replace('.json','_theta.csv'))
print(json.dumps(R,indent=1,default=str)[:9000])
