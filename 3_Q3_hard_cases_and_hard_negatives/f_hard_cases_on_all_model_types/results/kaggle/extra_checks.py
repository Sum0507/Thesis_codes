# (1) HN vs moved threshold at the same false-alarm rate, (2) short-AI recall on the normal test, for the 5 transformers (seed 42).
import pickle, numpy as np, pandas as pd
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.split('.')[0] in ('pandas','numpy') or (mod,name) in {('collections','OrderedDict'),('builtins','set'),('builtins','frozenset'),('builtins','slice')}: return super().find_class(mod,name)
        raise pickle.UnpicklingError(f'blocked {mod}.{name}')
import os; D=os.path.dirname(os.path.abspath(__file__))+'/'; ROOT=D+'../../../../'  # package-relative paths
K=U(open(D+'state_v4_hardcases.pkl','rb')).load()['PRED']
ALL=pd.read_csv(ROOT+'0_data/bangla_clean_v4.csv',usecols=['text']); W=ALL.text.str.split().str.len()
FOLDS=['Gemini','ChatGPT','DeepSeek','Grok-4 Fast','Others']; rows=[]; rows2=[]
for m in ['BanglaBERT (full)','BanglaBERT (lora)','IndicBERT v2 (full)','MuRIL (full)','XLM-RoBERTa (full)']:
    fa=[];cn=[];ch=[]
    for f in FOLDS:
        h=K[(f,m,'raw+hard',42,'paraphrase')]; n=K[(f,m,'raw+hard+hn',42,'paraphrase')]; y=n.y.values; H=y==0; A=~H
        a=(n.prob.values[H]>=.5).mean(); t=np.quantile(h.prob.values[H],1-a)
        fa.append(a); cn.append((n.prob.values[A]>=.5).mean()); ch.append((h.prob.values[A]>=t).mean())
    rows.append(dict(model=m,FA_HN=np.mean(fa),caught_HN=np.mean(cn),caught_hard_same_FA=np.mean(ch),gain_pts=100*(np.mean(cn)-np.mean(ch))))
    for cond in ['raw+hard','raw+hard+hn']:
        rec=[]
        for f in FOLDS:
            d=K[(f,m,cond,42,'test')]; w=W.loc[d.index].values; s=(d.y.values==1)&(w<100)
            rec.append(((d.prob.values>=.5)&s).sum()/max(s.sum(),1))
        rows2.append(dict(model=m,cond=cond,short_AI_recall=np.mean(rec)))
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(pd.DataFrame(rows2).pivot(index='model',columns='cond',values='short_AI_recall').round(3).to_string())
pd.DataFrame(rows).to_csv(D+'hn_vs_threshold_transformers.csv',index=False); pd.DataFrame(rows2).to_csv(D+'short_ai_recall_transformers.csv',index=False)
