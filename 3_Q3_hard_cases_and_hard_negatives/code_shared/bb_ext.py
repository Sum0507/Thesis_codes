# Score the external (Rupa & Roy) texts with the Track A BanglaBERT full model (model_lime: seed 42, Grok-4 Fast held out, max len 256).
# Input: ext_scores_<seed>.csv written by v4_cnn_ablation.py ext (texts already BUET-normalised). Output: ext_bb.csv (ID, p_bb).
import sys, os, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(int(os.environ.get('THREADS', '2')))
src, mdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
E = pd.read_csv(src); tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForSequenceClassification.from_pretrained(mdir).eval()
ps = []
with torch.no_grad():
    for i in range(0, len(E), 32):
        b = tok(list(E.text.iloc[i:i + 32].astype(str)), truncation=True, max_length=256, padding=True, return_tensors='pt')
        ps.append(torch.softmax(model(**b).logits, -1)[:, 1].numpy())
        if i % 640 == 0: print(i, flush=True)
E['p_bb'] = np.concatenate(ps); E[['ID', 'p_bb']].to_csv(out, index=False); print('done', len(E))
