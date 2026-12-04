"""Step 3: final-paper analyses: word-vector embeddings, robustness to hit threshold,
position-controlled regressions (topics and 'upside'), within-position log-odds."""
import pandas as pd, numpy as np, json, sys, re, warnings
warnings.filterwarnings('ignore')
import spacy, statsmodels.api as sm
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
d=pd.read_csv(sys.argv[1]); theta=pd.read_csv(sys.argv[2],index_col=0); allm=pd.read_csv(sys.argv[3]); OUT=sys.argv[4]
R={}
names=set(w.lower() for n in allm.player_name for w in str(n).replace('.',' ').split())
stop=list(ENGLISH_STOP_WORDS|names)
vec=lambda: TfidfVectorizer(stop_words=stop,min_df=5,max_df=0.5,ngram_range=(1,2),sublinear_tf=True)
pos=pd.get_dummies(d.pos_group,drop_first=True).astype(float)
base=pd.concat([d[['logpick']],pos],axis=1).values
# averaged word vectors (spaCy en_core_web_md, 300 dims)
nlp=spacy.load('en_core_web_md',disable=['parser','ner','tagger','lemmatizer','attribute_ruler'])
E=np.vstack([doc.vector for doc in nlp.pipe(d.text.tolist(),batch_size=64)])
def run(y,feat,seeds=range(5)):
    res={'base':[],'text':[],'both':[]}
    for s in seeds:
        sk=StratifiedKFold(5,shuffle=True,random_state=s); pb=np.zeros(len(y)); pt=np.zeros(len(y)); pc=np.zeros(len(y))
        for tr,te in sk.split(base,y):
            if feat=='tfidf':
                v=vec().fit(d.text.iloc[tr]); Xtr=v.transform(d.text.iloc[tr]); Xte=v.transform(d.text.iloc[te]); tc=LogisticRegression(C=1,max_iter=3000,class_weight='balanced')
            else:
                Xtr=E[tr]; Xte=E[te]; tc=make_pipeline(StandardScaler(),LogisticRegression(C=0.05,max_iter=3000,class_weight='balanced'))
            oof=cross_val_predict(tc,Xtr,y[tr],cv=StratifiedKFold(5,shuffle=True,random_state=99),method='decision_function')
            tc.fit(Xtr,y[tr]); tte=tc.decision_function(Xte); pt[te]=tte
            pb[te]=LogisticRegression(max_iter=2000,class_weight='balanced').fit(base[tr],y[tr]).predict_proba(base[te])[:,1]
            pc[te]=LogisticRegression(max_iter=2000,class_weight='balanced').fit(np.c_[base[tr],oof],y[tr]).predict_proba(np.c_[base[te],tte])[:,1]
        res['base'].append(roc_auc_score(y,pb)); res['text'].append(roc_auc_score(y,pt)); res['both'].append(roc_auc_score(y,pc))
    return {k:[round(np.mean(v),3),round(np.std(v),3)] for k,v in res.items()}
R['emb_hit']=run(d.hit.values,'emb'); R['emb_beat']=run(d.beat_slot.values,'emb')
# robustness: different starter thresholds (TF-IDF)
for k in [1,3]:
    y=(d.seasons_started>=k).astype(int).values; R[f'thr{k}']={'rate':round(y.mean(),3),**run(y,'tfidf',seeds=range(3))}
# topic regressions with controls, BH correction
labels=['Effort and flashes','Line play and blocking','Production and injuries','Ball-carrier skills','Draft projection',
        'Pass-rush development','Special teams and role','Starter outlook and character','Coverage','Box-score stats']
theta.index=theta.index.astype(int)
# drafted rows were saved in the same order as reports.csv filtered to drafted
dr_idx=allm.index[allm.drafted]; T=theta.loc[dr_idx].values
ctrl=sm.add_constant(pd.concat([d[['logpick']],pos],axis=1).astype(float))
for lab in ['hit','beat_slot']:
    rows=[]
    for k in range(10):
        X=ctrl.copy(); X['topic']=T[:,k]*10  # per 10 percentage points of report
        f=sm.Logit(d[lab].values,X).fit(disp=0); rows.append([labels[k],round(f.params['topic'],3),round(f.bse['topic'],3),f.pvalues['topic']])
    q=multipletests([r[3] for r in rows],method='fdr_bh')[1]
    R[f'topic_reg_{lab}']=[r[:3]+[round(r[3],4),round(qq,4)] for r,qq in zip(rows,q)]
# 'upside' and other hedge words, controlling for pick and position
for w in ['upside','limited','plug-and-play','elite']:
    X=ctrl.copy(); X['w']=d.text.str.lower().str.contains(r'\b'+re.escape(w)+r'\b').astype(float)
    for lab in ['hit','beat_slot']:
        f=sm.Logit(d[lab].values,X).fit(disp=0); R[f'word_{w}_{lab}']=[int(X.w.sum()),round(f.params['w'],3),round(f.bse['w'],3),round(f.pvalues['w'],4),round(np.exp(f.params['w']),2)]
# within-position log-odds for the four biggest groups
cv=CountVectorizer(stop_words=stop,min_df=10,token_pattern=r"(?u)\b[a-z][a-z\-]*[a-z]\b")
C=cv.fit_transform(d.text); vocab=np.array(cv.get_feature_names_out()); a=np.asarray(C.sum(0)).ravel(); a0=a.sum()
R['within_pos']={}
for g in ['DB','DL','OL','WR','LB']:
    msk=(d.pos_group==g).values; Cg=C[msk]; y=d.hit.values[msk]==1
    yi=np.asarray(Cg[y].sum(0)).ravel(); yj=np.asarray(Cg[~y].sum(0)).ravel(); ni=yi.sum(); nj=yj.sum()
    z=(np.log((yi+a)/(ni+a0-yi-a))-np.log((yj+a)/(nj+a0-yj-a)))/np.sqrt(1/(yi+a)+1/(yj+a)); o=np.argsort(z)
    R['within_pos'][g]={'n':int(msk.sum()),'hit':[vocab[i] for i in o[::-1][:6]],'miss':[vocab[i] for i in o[:6]]}
json.dump(R,open(OUT,'w'),indent=1,default=str); print(json.dumps(R,indent=0,default=str))
