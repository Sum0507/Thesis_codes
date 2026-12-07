# ===== RQ1 improved: RAIDAR-style feature classifier on the existing Gemini rewrites =====
# Uses the 1,000 leave-one-generator-out test texts already rewritten by Gemini (RQ1-RQ3 run).
# Option 1: many change-measurements -> small classifier, trained on 4 generator groups, tested on the 5th.
# Option 3: the same features stacked with the new detector's score.
import glob, re, unicodedata, numpy as np, pandas as pd, regex
from rapidfuzz.distance import Levenshtein
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, precision_recall_fscore_support
R = pd.read_csv(sorted(glob.glob('/kaggle/input/**/gemini_rewrites_folds.csv', recursive=True))[0], index_col=0)
print('rewrites:', len(R), R.fold.value_counts().to_dict(), '| missing rewrites:', R.rewrite.isna().sum())
R = R[R.rewrite.notna()].copy()
def norm(s):
    s = unicodedata.normalize('NFC', str(s))
    for z in '​‌‍﻿': s = s.replace(z, '')
    return ' '.join(s.split())
def ngrams(w, n): return set(zip(*[w[i:] for i in range(n)]))
def jac(a, b): return len(a & b) / max(1, len(a | b))
def feats(orig, rw):
    a, b = norm(str(orig)[:1200]), norm(rw)          # Gemini saw the first 1,200 characters
    wa, wb = a.split(), b.split(); ga, gb = regex.findall(r'\X', a), regex.findall(r'\X', b)
    ops = Levenshtein.editops(wa, wb); n = max(1, len(wa))
    f = dict(d_char=Levenshtein.normalized_distance(a, b), d_word=Levenshtein.normalized_distance(wa, wb),
             d_graph=Levenshtein.normalized_distance(ga, gb),
             w_ins=sum(o.tag == 'insert' for o in ops) / n, w_del=sum(o.tag == 'delete' for o in ops) / n,
             w_rep=sum(o.tag == 'replace' for o in ops) / n,
             len_ratio_w=len(wb) / n, len_ratio_c=len(b) / max(1, len(a)),
             punct_change=abs(len(re.findall(r'[।,;:!?\-"“”]', b)) - len(re.findall(r'[।,;:!?\-"“”]', a))) / n)
    for k in (1, 2, 3): f[f'jac_w{k}'] = jac(ngrams(wa, k), ngrams(wb, k))
    f['jac_c3'] = jac(ngrams(list(a), 3), ngrams(list(b), 3)); f['jac_c5'] = jac(ngrams(list(a), 5), ngrams(list(b), 5))
    f['kept_words'] = len(set(wa) & set(wb)) / max(1, len(set(wa)))
    return f
F = pd.DataFrame([feats(t, r) for t, r in zip(R.text, R.rewrite)], index=R.index)
X = F.values; y = R.label.values; folds = R.fold.values; rows = R.index.values
FOLDS = ['ChatGPT', 'DeepSeek', 'Gemini', 'Grok-4 Fast', 'Others']
def metr(yt, p, thr=0.5):
    pred = (p >= thr).astype(int); pr, rc, f1, _ = precision_recall_fscore_support(yt, pred, labels=[0, 1], zero_division=0)
    return dict(macro_f1=f1.mean(), ai_prec=pr[1], ai_rec=rc[1], mcc=matthews_corrcoef(yt, pred), auc=roc_auc_score(yt, p))
def logo(Xm, name, model_fn):
    out = []; P = np.zeros(len(y))
    for f in FOLDS:
        te = folds == f; tr = ~te & ~np.isin(rows, rows[te])      # same human text never in train and test
        m = model_fn().fit(Xm[tr], y[tr]); p = m.predict_proba(Xm[te])[:, 1]; P[te] = p
        out.append(dict(method=name, fold=f, **metr(y[te], p)))
    out.append(dict(method=name, fold='ALL', **metr(y, P))); return out
LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced'))
GB = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=42)
res = []
# baseline: single distance, direction/threshold learned on the other folds (fair version of the old RQ1 score)
for col in ['d_char', 'd_word', 'd_graph']:
    res += logo(F[[col]].values, f'Single distance ({col}) + LR', LR)
res += logo(X, 'RAIDAR-style features + LR', LR)
res += logo(X, 'RAIDAR-style features + boosted trees', GB)
T = pd.DataFrame(res); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print('\n===== RQ1 improved: AUC per held-out generator =====\n', T.pivot_table(index='method', columns='fold', values='auc').round(3).to_string())
print('\nmacro-F1:\n', T.pivot_table(index='method', columns='fold', values='macro_f1').round(3).to_string())
print('\nMCC:\n', T.pivot_table(index='method', columns='fold', values='mcc').round(3).to_string())
m = LR().fit(X, y); coef = pd.Series(m[-1].coef_[0], index=F.columns).sort_values()
print('\nfeature weights (positive = more AI):\n', coef.round(2).to_string())
print('\nmean feature, human vs AI:\n', F.groupby(y).mean().T.round(3).to_string())
# ---- Option 3: stack with the new detector (BanglaBERT LoRA + hard-case, mean over 3 seeds) ----
E1 = pd.read_pickle(sorted(glob.glob('/kaggle/input/**/E1_preds.pkl', recursive=True))[0])
det = {}
for (seed, fold, model), d in E1.items():
    if model == 'BanglaBERT (lora) + hard-case':
        for r, p in d.prob.items(): det.setdefault((fold, r), []).append(p)
D = np.array([np.mean(det.get((f, r), [np.nan])) for f, r in zip(folds, rows)]); ok = ~np.isnan(D)
print('\ndetector scores found for', ok.sum(), 'of', len(D), 'texts')
lg = np.log(np.clip(D, 1e-4, 1 - 1e-4) / (1 - np.clip(D, 1e-4, 1 - 1e-4)))
y0, f0, r0 = y, folds, rows
y, folds, rows = y0[ok], f0[ok], r0[ok]
res2 = [dict(method='Detector alone (0.5)', fold=f, **metr(y[folds == f], D[ok][folds == f])) for f in FOLDS]
res2.append(dict(method='Detector alone (0.5)', fold='ALL', **metr(y, D[ok])))
res2 += logo(lg[ok].reshape(-1, 1), 'Detector score + LR', LR)
res2 += logo(np.column_stack([lg[ok], X[ok]]), 'Detector + rewrite features + LR', LR)
T2 = pd.DataFrame(res2)
print('\n===== Option 3: detector + rewrite features (same texts) =====')
print('macro-F1:\n', T2.pivot_table(index='method', columns='fold', values='macro_f1').round(3).to_string())
print('AUC:\n', T2.pivot_table(index='method', columns='fold', values='auc').round(3).to_string())
pd.concat([T, T2]).to_csv('/kaggle/working/rq1_improved_results.csv', index=False); F.assign(label=y0, fold=f0).to_csv('/kaggle/working/rq1_rewrite_features.csv')
