# Examiner checks on SAVED predictions (no training):
# A) Is hard negatives (HN) just a threshold shift? Compare HN at 0.5 with the hard-only model at a threshold
#    chosen (oracle, on the same test humans) to give the SAME false-alarm rate. Pair-cluster bootstrap CI.
# B) Does HN make the detector miss SHORT AI texts on the normal unseen-generator test? Recall/FA by length bin.
import pickle, numpy as np, pandas as pd
import os; HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,'..')+'/'; Q=ROOT+'3_Q3_hard_cases_and_hard_negatives/'  # package-relative paths
FOLDS=['Gemini','ChatGPT','DeepSeek','Grok-4 Fast','Others']
ALL=pd.read_csv(ROOT+'0_data/bangla_clean_v4.csv',usecols=['subset','pair_id','label','text'])
W=ALL.text.str.split().str.len()
def load(split):
    src={}
    for s in (42,43,44):
        c=pickle.load(open(Q+f'c_charCNN_plain_vs_hard_3seeds_claude/pred_v4_proposed_cnn_{s}.pkl','rb'))
        h=pickle.load(open(Q+f'e_charCNN_hard_negatives_3seeds_claude/pred_HN_seed{s}.pkl','rb'))
        for f in FOLDS:
            src.setdefault('CNN plain',{})[(f,s)]=c[(f,'Char-CNN from scratch (1 MB)','raw',s,split)]
            src.setdefault('CNN +hard',{})[(f,s)]=c[(f,'Char-CNN from scratch + hard cases','raw',s,split)]
            src.setdefault('CNN +hard+HN',{})[(f,s)]=h[(f,'CNN + hard cases + hard negatives','raw',s,split)]
    st=pickle.load(open(Q+'f_hard_cases_on_all_model_types/results/classical_state_v4_hardcases.pkl','rb'))['PRED']
    for m in ['LR','SVM','RF','NB']:
        for cond,lab in [('raw+hard','+hard'),('raw+hard+hn','+hard+HN')]:
            src[f'{m} {lab}']={(f,42):st[(f,m+'+TF-IDF',cond,42,split)] for f in FOLDS}
    for k,v in src.items():
        for df in v.values(): assert (ALL.label.loc[df.index].values==df.y.values).all(), k
    return src
# ---- A
par=ALL[ALL.subset=='paraphrase']; IDX=par.index.values; y=par.label.values; h=y==0; a=~h
pid=par.pair_id.fillna(pd.Series(-IDX-1,index=par.index)).values
src=load('paraphrase'); M={k:np.stack([v[key].prob.values for key in sorted(v)]) for k,v in src.items()}
def op(hard,hn,idx):
    yy=y[idx]; hh=yy==0; aa=~hh; out=[]
    for ph,pn in zip(hard[:,idx],hn[:,idx]):
        fa=(pn[hh]>=.5).mean(); cn=(pn[aa]>=.5).mean()
        t=np.quantile(ph[hh],1-fa); ch=(ph[aa]>=t).mean()   # hard-only model moved to the same FA
        out.append((fa,cn,ch,t))
    return np.array(out).mean(0)
U=np.unique(pid); grp={u:np.where(pid==u)[0] for u in U}; rng=np.random.RandomState(42)
boots=[np.concatenate([grp[u] for u in rng.choice(U,len(U))]) for _ in range(1000)]
rows=[]
for m in ['CNN','LR','SVM','RF','NB']:
    hk,nk=f'{m} +hard',f'{m} +hard+HN'; base=op(M[hk],M[nk],np.arange(len(y)))
    d=np.array([ (lambda r: r[1]-r[2])(op(M[hk],M[nk],b)) for b in boots])
    rows.append(dict(model=m,seeds=M[hk].shape[0]//5,FA_HN=round(base[0],3),caught_HN=round(base[1],3),caught_hard_same_FA=round(base[2],3),
                     gain=round(base[1]-base[2],3),ci=f'[{np.percentile(d,2.5):.3f},{np.percentile(d,97.5):.3f}]',p=round(max(2*min((d<=0).mean(),(d>=0).mean()),1/1000),3),hard_thr_needed=round(base[3],2)))
A=pd.DataFrame(rows); print(A.to_string(index=False)); A.to_csv(HERE+'/hn_vs_threshold.csv',index=False)
# ---- B
src=load('test'); rows=[]
bins=[(0,100,'<100'),(100,200,'100-199'),(200,10**6,'200+')]
for k,v in src.items():
    for key,df in v.items():
        w=W.loc[df.index].values; pr=df.prob.values>=.5; yy=df.y.values
        for lo,hi,lab in bins:
            m=(w>=lo)&(w<hi)
            rows.append(dict(model=k,seed=key[1],fold=key[0],bin=lab,ai_n=int((m&(yy==1)).sum()),hum_n=int((m&(yy==0)).sum()),
                             ai_caught=(pr&m&(yy==1)).sum(),fa=(pr&m&(yy==0)).sum()))
B=pd.DataFrame(rows); g=B.groupby(['model','seed','bin'])[['ai_n','hum_n','ai_caught','fa']].sum().reset_index()
g['recall']=g.ai_caught/g.ai_n.clip(lower=1); g['FA']=g.fa/g.hum_n.clip(lower=1)
T=g.groupby(['model','bin'])[['recall','FA','ai_n','hum_n']].mean().round(3).unstack('bin')
print(T.to_string()); T.to_csv(HERE+'/normal_test_by_length.csv')
