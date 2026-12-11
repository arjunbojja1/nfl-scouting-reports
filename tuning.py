"""Step 6: sensitivity of results to regularization strength, and held-out perplexity for choosing the number of LDA topics."""
import sys, numpy as np, pandas as pd, warnings, json
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import LatentDirichletAllocation
from scipy.stats import spearmanr
m=pd.read_csv(sys.argv[1]); d=pd.read_csv(sys.argv[2]); R={}
names=set(w.lower() for n in m.player_name for w in str(n).replace('.',' ').split()); stop=list(ENGLISH_STOP_WORDS|names)
vec=lambda: TfidfVectorizer(stop_words=stop,min_df=5,max_df=0.5,ngram_range=(1,2),sublinear_tf=True)
pos=pd.get_dummies(d.pos_group,drop_first=True).astype(float); base=pd.concat([d[['logpick']],pos],axis=1).values; y=d.hit.values
sk=StratifiedKFold(5,shuffle=True,random_state=0)
def run(C):
    pt=np.zeros(len(d)); pc=np.zeros(len(d))
    for tr,te in sk.split(base,y):
        v=vec().fit(d.text.iloc[tr]); Xtr=v.transform(d.text.iloc[tr]); Xte=v.transform(d.text.iloc[te])
        tc=LogisticRegression(C=C,max_iter=3000,class_weight='balanced')
        oof=cross_val_predict(tc,Xtr,y[tr],cv=StratifiedKFold(5,shuffle=True,random_state=99),method='decision_function'); tc.fit(Xtr,y[tr]); t=tc.decision_function(Xte); pt[te]=t
        pc[te]=LogisticRegression(max_iter=2000,class_weight='balanced').fit(np.c_[base[tr],oof],y[tr]).predict_proba(np.c_[base[te],t])[:,1]
    return round(roc_auc_score(y,pt),3), round(roc_auc_score(y,pc),3)
R['C_grid']={C:run(C) for C in [0.1,0.3,1,3,10]}
# nested: pick C by inner CV AUC
chosen=[]; pt=np.zeros(len(d))
for tr,te in sk.split(base,y):
    g=GridSearchCV(make_pipeline(vec(),LogisticRegression(max_iter=3000,class_weight='balanced')),{'logisticregression__C':[0.1,0.3,1,3,10]},scoring='roc_auc',cv=StratifiedKFold(5,shuffle=True,random_state=99))
    g.fit(d.text.iloc[tr],y[tr]); chosen.append(g.best_params_['logisticregression__C']); pt[te]=g.decision_function(d.text.iloc[te])
R['nested_C_chosen']=chosen; R['nested_text_auc']=round(roc_auc_score(y,pt),3)
# ridge alpha
kf=KFold(5,shuffle=True,random_state=0); R['ridge']={}
for a in [0.1,1,10]:
    pr=np.zeros(len(d))
    for tr,te in kf.split(d):
        v=vec().fit(d.text.iloc[tr]); pr[te]=Ridge(alpha=a).fit(v.transform(d.text.iloc[tr]),d.logpick.iloc[tr]).predict(v.transform(d.text.iloc[te]))
    R['ridge'][a]=round(spearmanr(pr,d.overall).correlation,3)
# LDA held-out perplexity
cv=CountVectorizer(stop_words=stop,min_df=10,max_df=0.4,token_pattern=r"(?u)\b[a-z][a-z\-]*[a-z]\b")
rng=np.random.RandomState(0); idx=rng.permutation(len(m)); cut=int(0.8*len(m))
Xtr=cv.fit_transform(m.text.iloc[idx[:cut]]); Xte=cv.transform(m.text.iloc[idx[cut:]])
R['lda_perplexity']={k:round(LatentDirichletAllocation(n_components=k,random_state=0,learning_method='batch',max_iter=50).fit(Xtr).perplexity(Xte),1) for k in [5,10,15,20]}
json.dump(R,open('tuning.json','w'),indent=1,default=str); print(json.dumps(R,default=str))
