# ---------- shared: cleaned 14,133-text dataset, near-duplicate clusters, leave-one-generator-out folds ----------
import os, re, glob, time, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, average_precision_score, matthews_corrcoef, f1_score
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
path = sorted(glob.glob('/kaggle/input/**/bangla_clean*.csv', recursive=True))[0]
df = pd.read_csv(path).reset_index(drop=True); assert len(df) == 14133, len(df)
print('data', path, df.label.value_counts().to_dict())
X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True).fit_transform(df.text)
n = X.shape[0]; rows, cols = [], []
for s in range(0, n, 500):
    sim = (X[s:s + 500] @ X.T).toarray(); r, c = np.where(sim >= 0.80); k = (r + s) != c
    rows.append(r[k] + s); cols.append(c[k])
rows, cols = np.concatenate(rows), np.concatenate(cols)
_, df['cluster'] = connected_components(csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
FOLDS = {'Gemini': ['Gemini'], 'ChatGPT': ['ChatGPT'], 'DeepSeek': ['DeepSeek'], 'Grok-4 Fast': ['Grok-4 Fast'],
         'Others': ['Kimi K2.5', 'Claude AI', 'GLM 4.7', 'Grok-4.1 Fast', 'Qwen 3 Max', 'Copilot']}
def make_fold(df, holdout_gens, seed=42):
    rng = np.random.RandomState(seed)
    ai_test = df[(df.label == 1) & (df.generator.isin(holdout_gens))]; human = df[df.label == 0]
    sizes = human.groupby('cluster').size(); order = sizes.index.to_numpy().copy(); rng.shuffle(order)
    chosen, tot = [], 0
    for c in order:
        if tot >= len(ai_test): break
        chosen.append(c); tot += sizes[c]
    test = pd.concat([ai_test, human[human.cluster.isin(chosen)]]); train = df.drop(test.index)
    train = train[~train.cluster.isin(test.cluster.unique())]
    return train.copy(), test.copy()
FOLD = {f: make_fold(df, g) for f, g in FOLDS.items()}
for f, (tr, te) in FOLD.items(): print(f'fold {f}: train {len(tr)} test {len(te)}')
def evaluate(y, p, thr=0.5):
    y = np.asarray(y); p = np.asarray(p, float); pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return dict(acc=accuracy_score(y, pred), macro_f1=f1.mean(), ai_prec=pr[1], ai_rec=rc[1], ai_f1=f1[1],
                mcc=matthews_corrcoef(y, pred), roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))
def run_lr(train, test):
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), min_df=2, max_features=50000)
    clf = LogisticRegression(max_iter=1000, class_weight='balanced').fit(vec.fit_transform(train.text), train.label)
    return clf.predict_proba(vec.transform(test.text))[:, 1], clf.coef_.size + clf.intercept_.size
