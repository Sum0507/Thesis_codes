# Paired tests on the paraphrase set, seed 42, 5 folds (mean over folds), pair-cluster bootstrap (1000).
# A = Track A (pred_v4.pkl, raw), H = + hard cases, N = + hard cases + hard negatives (Kaggle state.pkl).
import pickle, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, f1_score
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.split('.')[0] in ('pandas','numpy') or (mod,name) in {('collections','OrderedDict'),('builtins','set'),('builtins','frozenset'),('builtins','slice'),('builtins','complex'),('builtins','bytearray')}:
            return super().find_class(mod,name)
        raise pickle.UnpicklingError(f'blocked {mod}.{name}')
import os; D=os.path.dirname(os.path.abspath(__file__))+'/'; ROOT=D+'../../../../'  # package-relative paths
K=U(open(D+'state_v4_hardcases.pkl','rb')).load()['PRED']; A=U(open(ROOT+'1_Q1_trackA_benchmark/results/pred_v4.pkl','rb')).load()
ALL=pd.read_csv(ROOT+'0_data/bangla_clean_v4.csv',usecols=['subset','pair_id','label'])
par=ALL[ALL.subset=='paraphrase']; IDX=par.index.values; y=par.label.values
pid=par.pair_id.fillna(pd.Series(-IDX-1,index=par.index)).values
FOLDS=['Gemini','ChatGPT','DeepSeek','Grok-4 Fast','Others']
def get(src,model,cond,seed=42,kind='K'):
    out={}
    for f in FOLDS:
        df=src[(f,model,cond,seed,'paraphrase')] if kind=='A' else src[(f,model,cond,seed,'paraphrase')]
        assert (df.index.values==IDX).all() and (df.y.values==y).all(), (model,cond,f)
        out[f]=df.prob.values
    return out
def met(P,idx):
    yy=y[idx]; f1=[];au=[];fa=[];c5=[]
    for f in FOLDS:
        p=P[f][idx]; pr=(p>=.5).astype(int)
        f1.append(f1_score(yy,pr,average='macro')); au.append(roc_auc_score(yy,p))
        h=yy==0; fa.append(pr[h].mean())
        fpr,tpr,_=roc_curve(yy,p); c5.append(np.interp(0.05,fpr,tpr))
    return np.array([np.mean(f1),np.mean(au),np.mean(fa),np.mean(c5)])  # F1, AUC, FA, caught@5%
U_=np.unique(pid); grp={u:np.where(pid==u)[0] for u in U_}; rng=np.random.RandomState(42)
B=1000; boots=[np.concatenate([grp[u] for u in rng.choice(U_,len(U_))]) for _ in range(B)]
rows=[]
for m in ['BanglaBERT (full)','BanglaBERT (lora)','IndicBERT v2 (full)','MuRIL (full)','XLM-RoBERTa (full)']:
    Pa=get(A,m,'raw',42,'A'); Ph=get(K,m,'raw+hard'); Pn=get(K,m,'raw+hard+hn')
    for lab,(x,z,nx,nz) in {'Track A -> +hard':(Pa,Ph,'A','H'),'Track A -> +hard+HN':(Pa,Pn,'A','N'),'+hard -> +hard+HN':(Ph,Pn,'H','N')}.items():
        base=met(z,np.arange(len(y)))-met(x,np.arange(len(y)))
        bs=np.array([met(z,b)-met(x,b) for b in boots])
        lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
        p=[max(2*min((bs[:,i]<=0).mean(),(bs[:,i]>=0).mean()),1/B) for i in range(4)]
        rows.append(dict(model=m,comparison=lab,dF1=base[0],dF1_lo=lo[0],dF1_hi=hi[0],p_F1=round(p[0],4),dAUC=base[1],dAUC_lo=lo[1],dAUC_hi=hi[1],
                         dFA_pts=100*base[2],dFA_lo=100*lo[2],dFA_hi=100*hi[2],dCaught5_pts=100*base[3],dCaught5_lo=100*lo[3],dCaught5_hi=100*hi[3],p_caught5=round(p[3],4)))
R=pd.DataFrame(rows); R.to_csv(D+'big_tests.csv',index=False)
pd.set_option('display.width',250)
print(R.round(3).to_string(index=False))
