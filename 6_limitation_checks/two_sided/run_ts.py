import os, re, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
torch.set_num_threads(4); SEED=42
import emoji, regex
if not hasattr(emoji,'get_emoji_regexp'):
    _E=sorted(emoji.EMOJI_DATA,key=len,reverse=True); emoji.get_emoji_regexp=lambda: regex.compile('('+'|'.join(regex.escape(x) for x in _E)+')')
from normalizer import normalize as bn
NORM=lambda s: re.sub(r'\s+',' ',bn(str(s))).strip()
ALL=pd.read_csv('/mnt/project-files/track-a-v4/bangla_clean_v4.csv').reset_index(drop=True); ALL['text']=ALL.text.map(NORM)
T=pd.read_csv('test_texts.csv'); T['text']=T.text.map(NORM)
HARD=pd.read_csv('/mnt/project-files/trackb-v4/hardcases-colab/hardcases_v4.csv'); HARD['human_snippet']=HARD.human_snippet.map(NORM); HARD['paraphrase']=HARD.paraphrase.map(NORM)
main=ALL[ALL.subset=='main']; para=ALL[ALL.subset=='paraphrase']
v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit(ALL.text)
Xm=v.transform(main.text); s1=(Xm@v.transform(para.text).T).max(1).toarray().ravel(); s2=(Xm@v.transform(T.text).T).max(1).toarray().ravel()
train=main[(s1<0.8)&(s2<0.5)].copy(); print('train',len(train),'dropped',len(main)-len(train),flush=True)
rng=np.random.RandomState(SEED); va_idx=rng.rand(len(train))<0.1; val=train[va_idx]; tr=train[~va_idx]
def snippet(t):
    acc,n=[],0
    for sn in re.split(r'(?<=[।?!])\s+',str(t)):
        acc.append(sn); n+=len(sn.split())
        if n>=50: break
    return ' '.join(' '.join(acc).split()[:90]) if n>=50 else None
k=HARD[HARD.v4_row.isin(tr.index)]
hum=tr[(tr.label==0)&~tr.index.isin(set(k.v4_row))]; sn=hum.text.map(snippet).dropna().sample(n=len(k),random_state=SEED)
base=tr[['text','label']]
SETS={'plain':base,
      'hard':pd.concat([base,pd.DataFrame({'text':k.paraphrase.values,'label':1}),pd.DataFrame({'text':k.human_snippet.values,'label':0})],ignore_index=True),
      'hard+hn':pd.concat([base,pd.DataFrame({'text':k.paraphrase.values,'label':1}),pd.DataFrame({'text':list(k.human_snippet.values)+list(sn.values),'label':0})],ignore_index=True)}
print({c:len(d) for c,d in SETS.items()},'pairs',len(k),flush=True)
OUT=[]
CL={'LR':lambda: LogisticRegression(max_iter=1000,class_weight='balanced'),
    'SVM':lambda: CalibratedClassifierCV(LinearSVC(C=0.5,class_weight='balanced'),cv=3),
    'RF':lambda: RandomForestClassifier(n_estimators=300,max_features='sqrt',min_samples_leaf=2,class_weight='balanced_subsample',n_jobs=-1,random_state=SEED)}
for c,d in SETS.items():
    d=d.sample(frac=1,random_state=SEED)
    for m,mk in CL.items():
        vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(1,3),min_df=2,max_features=50000); clf=mk().fit(vec.fit_transform(d.text),d.label)
        OUT.append(pd.DataFrame({'id':T.id,'type':T.type,'model':m,'cond':c,'prob':clf.predict_proba(vec.transform(T.text))[:,1]}))
        print(m,c,'done',flush=True)
    pd.concat(OUT).to_csv('scores.csv',index=False)
# CNN (same as v4_trackb_run.py)
L=1200
class CNN(nn.Module):
    def __init__(s,V,E=64,C=128):
        super().__init__(); s.emb=nn.Embedding(V,E,padding_idx=0)
        s.convs=nn.ModuleList([nn.Conv1d(E,C,k_,padding=k_//2) for k_ in (3,5,7)]); s.conv2=nn.ModuleList([nn.Conv1d(C,C,3,padding=1) for _ in range(3)])
        s.drop=nn.Dropout(0.3); s.out=nn.Linear(6*C,2)
    def forward(s,x):
        m=(x>0).unsqueeze(1).float(); h=s.emb(x).transpose(1,2); feats=[]
        for c1,c2 in zip(s.convs,s.conv2):
            z=Fn.relu(c2(Fn.max_pool1d(Fn.relu(c1(h)),2))); mm=Fn.max_pool1d(m,2)[:,:,:z.shape[2]]
            feats+=[(z*mm).sum(2)/mm.sum(2).clamp(min=1),(z-(1-mm)*1e4).max(2).values]
        return s.out(s.drop(torch.cat(feats,1)))
def encode(texts,vocab,train=False):
    Xc=np.zeros((len(texts),L),dtype=np.int64)
    for i,t in enumerate(texts):
        t=str(t)
        if train and len(t)>L: st=np.random.randint(0,len(t)-L+1); t=t[st:st+L]
        ids=[vocab.get(ch,1) for ch in t[:L]]; Xc[i,:len(ids)]=ids
    return torch.tensor(Xc)
def predict(model,texts,vocab,bs=256):
    Xc=encode(list(texts),vocab); model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(Xc),bs): out.append(torch.softmax(model(Xc[i:i+bs]),1)[:,1])
    return torch.cat(out).numpy()
for c,d in SETS.items():
    torch.manual_seed(SEED); np.random.seed(SEED); trt=list(d.text); y=torch.tensor(d.label.values)
    cnt=pd.Series(list(''.join(trt))).value_counts(); vocab={ch:i+2 for i,ch in enumerate(cnt[cnt>=5].index)}
    model=CNN(len(vocab)+2); opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4)
    w=torch.tensor([len(y)/(2*(y==0).sum()),len(y)/(2*(y==1).sum())]).float(); best,state=-1,None
    for ep in range(6):
        model.train(); Xc=encode(trt,vocab,True); perm=torch.randperm(len(y))
        for j in range(0,len(y),64):
            b=perm[j:j+64]; loss=Fn.cross_entropy(model(Xc[b]),y[b],weight=w); opt.zero_grad(); loss.backward(); opt.step()
        f1=f1_score(val.label,(predict(model,val.text,vocab)>=.5).astype(int),average='macro')
        if f1>best: best,state=f1,{kk:vv.clone() for kk,vv in model.state_dict().items()}
        print('cnn',c,ep,round(f1,4),flush=True)
    model.load_state_dict(state)
    OUT.append(pd.DataFrame({'id':T.id,'type':T.type,'model':'CNN','cond':c,'prob':predict(model,T.text,vocab)}))
    pd.concat(OUT).to_csv('scores.csv',index=False)
print('ALL DONE')
