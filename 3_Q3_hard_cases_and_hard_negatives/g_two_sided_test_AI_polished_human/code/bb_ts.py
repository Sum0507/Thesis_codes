import re, numpy as np, pandas as pd, torch, emoji, regex
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(2)
if not hasattr(emoji,'get_emoji_regexp'):
    _E=sorted(emoji.EMOJI_DATA,key=len,reverse=True); emoji.get_emoji_regexp=lambda: regex.compile('('+'|'.join(regex.escape(x) for x in _E)+')')
from normalizer import normalize as bn
T=pd.read_csv('test_texts.csv'); T['text']=T.text.map(lambda s: re.sub(r'\s+',' ',bn(str(s))).strip())
m='../bb/model_lime'; tok=AutoTokenizer.from_pretrained(m); model=AutoModelForSequenceClassification.from_pretrained(m).eval(); ps=[]
with torch.no_grad():
    for i in range(0,len(T),32):
        b=tok(list(T.text.iloc[i:i+32]),truncation=True,max_length=256,padding=True,return_tensors='pt'); ps.append(torch.softmax(model(**b).logits,-1)[:,1].numpy())
pd.DataFrame({'id':T.id,'type':T.type,'model':'BanglaBERT (Track A)','cond':'plain','prob':np.concatenate(ps)}).to_csv('scores_bb.csv',index=False); print('done')
