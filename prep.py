"""Step 1: load ESPN profiles + nflverse draft picks, clean the 2016-2021 scouting reports, and join outcomes.
Usage: python prep.py <data_dir> reports.csv"""
import pandas as pd, numpy as np, re, html, sys
D=sys.argv[1]; OUT=sys.argv[2]
pr=pd.read_csv(f'{D}/nfl-draft-data/nfl_draft_prospects.csv')
pf=pd.read_csv(f'{D}/nfl-draft-data/nfl_draft_profiles.csv')
dp=pd.read_csv(f'{D}/draft_picks.csv')
m=pf[['player_id','text1']].merge(pr[['player_id','draft_year','player_name','pos_abbr','school','overall','round','grade','ovr_rk']],on='player_id')
m=m[m.draft_year.between(2016,2021)&m.text1.notna()].copy()
def clean(t):
    t=html.unescape(str(t)); t=re.sub(r'<[^>]+>',' ',t); return re.sub(r'\s+',' ',t).strip()
m['text']=m.text1.map(clean)
m['author']=m.text.str.extract(r'--\s*([A-Z][\w\.\' ]{3,30})\s*$')[0]
m['text']=m.text.str.replace(r'--\s*[A-Z][\w\.\' ]{3,30}\s*$','',regex=True).str.strip()
m['n_words']=m.text.str.split().str.len()
m=m[m.n_words>=20]
grp={'QB':'QB','RB':'RB','FB':'RB','WR':'WR','TE':'TE','OT':'OL','OG':'OL','C':'OL','G':'OL','T':'OL','OL':'OL','DE':'DL','DT':'DL','DL':'DL','NT':'DL','EDGE':'DL','OLB':'LB','ILB':'LB','LB':'LB','CB':'DB','S':'DB','DB':'DB','FS':'DB','SS':'DB','PK':'ST','K':'ST','P':'ST','LS':'ST'}
m['pos_group']=m.pos_abbr.map(grp).fillna('OTHER')
dp=dp.rename(columns={'season':'draft_year','pick':'overall'})[['draft_year','overall','pfr_player_name','seasons_started','w_av','games']]
m=m.merge(dp,on=['draft_year','overall'],how='left')
m['drafted']=m.overall.notna()
print(m.pos_group.value_counts().to_dict())
print('name mismatch sample:', m[m.drafted & (m.player_name.str.split().str[-1]!=m.pfr_player_name.str.split().str[-1])][['player_name','pfr_player_name']].head(8).values.tolist())
m.drop(columns='text1').to_csv(OUT,index=False)
print(len(m), m.drafted.sum(), m.w_av.notna().sum())
