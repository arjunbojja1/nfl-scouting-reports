"""Step 5: agreement between my hand labels and the LLM labels on 100 sampled sentences.
Usage: python label_agreement.py labels/human_labels.csv labels/llm_labels.csv"""
import sys, pandas as pd
from sklearn.metrics import cohen_kappa_score
h=pd.read_csv(sys.argv[1]); l=pd.read_csv(sys.argv[2])
d=h.merge(l,on='id',suffixes=('_human','_llm'))
for col in ['polarity','category']:
    a=d[f'{col}_human'].str.strip().str.lower(); b=d[f'{col}_llm'].str.strip().str.lower()
    print(f'{col}: agreement {(a==b).mean():.2f}, Cohen kappa {cohen_kappa_score(a,b):.3f}')
print(pd.crosstab(d.polarity_human,d.polarity_llm,rownames=['me'],colnames=['LLM']))
