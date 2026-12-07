# Limitation fixes 4 + 7 on SAVED predictions (no training).
# 7: paired cluster-bootstrap (resample paraphrase PAIRS) of the difference between two training conditions,
#    same texts, mean over 5 folds x available seeds. 4: usage rules (short-text abstain, uncertain band).
import pickle, numpy as np, pandas as pd
from scipy.stats import rankdata
import os; HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,'..')+'/'; Q=ROOT+'3_Q3_hard_cases_and_hard_negatives/'  # package-relative paths
FOLDS=['Gemini','ChatGPT','DeepSeek','Grok-4 Fast','Others']
A=pd.read_csv(ROOT+'0_data/bangla_clean_v4.csv',usecols=['subset','pair_id','label','text'])
par=A[A.subset=='paraphrase']; IDX=par.index.values; y=par.label.values
words=par.text.str.split().str.len().values
pid=par.pair_id.fillna(pd.Series(-IDX-1,index=par.index)).values
src={}
d=pickle.load(open(Q+'b_banglabert_A_B_D_teammate_kaggle/results/pred_v4_proposed_ALL.pkl','rb'))
for name,m in [('BB A plain','BanglaBERT mean-pool CE (our loop)'),('BB B +hard','BanglaBERT + hard cases'),('BB D +hard+contrastive','Proposed D (hard cases + contrastive)')]:
    src[name]={(f,s):d[(f,m,'raw',s,'paraphrase')] for f in FOLDS for s in (42,43,44)}
for s in (42,43,44):
    c=pickle.load(open(Q+f'c_charCNN_plain_vs_hard_3seeds_claude/pred_v4_proposed_cnn_{s}.pkl','rb'))
    src.setdefault('CNN plain',{}).update({(f,s):c[(f,'Char-CNN from scratch (1 MB)','raw',s,'paraphrase')] for f in FOLDS})
    src.setdefault('CNN +hard',{}).update({(f,s):c[(f,'Char-CNN from scratch + hard cases','raw',s,'paraphrase')] for f in FOLDS})
    h=pickle.load(open(Q+f'e_charCNN_hard_negatives_3seeds_claude/pred_HN_seed{s}.pkl','rb'))
    src.setdefault('CNN +hard+HN',{}).update({(f,s):h[(f,'CNN + hard cases + hard negatives','raw',s,'paraphrase')] for f in FOLDS})
st=pickle.load(open(Q+'f_hard_cases_on_all_model_types/results/classical_state_v4_hardcases.pkl','rb'))['PRED']
for m in ['LR','SVM','RF','NB']:
    for cond,lab in [('raw+hard','+hard'),('raw+hard+hn','+hard+HN')]:
        src[f'{m} {lab}']={(f,42):st[(f,m+'+TF-IDF',cond,42,'paraphrase')] for f in FOLDS}
ta=pickle.load(open(ROOT+'1_Q1_trackA_benchmark/results/pred_v4.pkl','rb'))
for m in ['LR','SVM','RF','NB']:
    src[f'{m} TrackA plain']={(f,42):ta[(f,m+'+TF-IDF','raw',42,'paraphrase')] for f in FOLDS}
M={}
for k,v in src.items():
    for key,df in v.items(): assert (df.index.values==IDX).all() and (df.y.values==y).all(), (k,key)
    M[k]=np.stack([v[key].prob.values for key in sorted(v)])   # (folds*seeds, n)
def metrics(p,yy):
    pr=p>=.5; h=yy==0; a=~h
    fa=pr[:,h].mean(1); caught=pr[:,a].mean(1)
    tp=(pr&a).sum(1); fp=(pr&h).sum(1); fn=((~pr)&a).sum(1); tn=((~pr)&h).sum(1)
    f1=(2*tp/np.maximum(2*tp+fp+fn,1)+2*tn/np.maximum(2*tn+fn+fp,1))/2
    r=np.apply_along_axis(rankdata,1,p); na,nh=a.sum(),h.sum(); auc=(r[:,a].sum(1)-na*(na+1)/2)/(na*nh)
    thr=np.quantile(p[:,h],.95,axis=1); t5=(p[:,a]>thr[:,None]).mean(1)
    return dict(F1=f1.mean(),AUC=auc.mean(),caught=caught.mean(),FA=fa.mean(),caught_at_5FA=t5.mean())
CMP=[(f'{m} TrackA plain',f'{m} +hard') for m in ['LR','SVM','RF','NB']]+[(f'{m} TrackA plain',f'{m} +hard+HN') for m in ['LR','SVM','RF','NB']]
U=np.unique(pid); grp={u:np.where(pid==u)[0] for u in U}; rng=np.random.RandomState(42); B=2000
boots=[np.concatenate([grp[u] for u in rng.choice(U,len(U))]) for _ in range(B)]
rows=[]
for x,z in CMP:
    base={k:metrics(M[z],y)[k]-metrics(M[x],y)[k] for k in ['F1','AUC','caught','FA','caught_at_5FA']}
    bd={k:[] for k in base}
    for b in boots:
        mx,mz=metrics(M[x][:,b],y[b]),metrics(M[z][:,b],y[b])
        for k in bd: bd[k].append(mz[k]-mx[k])
    for k in base:
        arr=np.array(bd[k]); lo,hi=np.percentile(arr,[2.5,97.5]); p=2*min((arr<=0).mean(),(arr>=0).mean())
        rows.append(dict(compare=f'{x} -> {z}',metric=k,diff=round(base[k],3),ci_lo=round(lo,3),ci_hi=round(hi,3),p=round(max(p,1/B),4),seeds=M[x].shape[0]//5))
R=pd.DataFrame(rows); R.to_csv(HERE+'/significance_classical_plain.csv',index=False)
print(R.pivot_table(index='compare',columns='metric',values='diff',sort=False).round(3).to_string())
print(R[R.metric.isin(['F1','AUC','FA'])].assign(ci=lambda t:'['+t.ci_lo.astype(str)+','+t.ci_hi.astype(str)+']')[['compare','metric','diff','ci','p']].to_string(index=False))
# ---- 4: usage rules
out=[]
for k in []:
    p=M[k]; h=y==0; a=~h
    for rule,mask in [('none',np.ones_like(p,bool)),('abstain <100 words',np.broadcast_to(words>=100,p.shape)),('abstain 0.4-0.6',(p<.4)|(p>.6)),('both',(words>=100)[None,:]&((p<.4)|(p>.6)))]:
        pr=p>=.5; fa=[(pr[i]&mask[i]&h).sum()/max((mask[i]&h).sum(),1) for i in range(len(p))]; ca=[(pr[i]&mask[i]&a).sum()/max((mask[i]&a).sum(),1) for i in range(len(p))]
        out.append(dict(model=k,rule=rule,answered=round(mask.mean(),3),answered_human=round(mask[:,h].mean(),3),FA=round(np.mean(fa),3),caught=round(np.mean(ca),3)))
O=pd.DataFrame(out); O.to_csv(HERE+'/usage_rules.csv',index=False); print(O.to_string(index=False))
print('para words: <100 share', (words<100).mean().round(3), 'human<100', (words[y==0]<100).mean().round(3))
