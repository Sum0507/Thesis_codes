import os, re, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
pd.set_option('display.width', 220)

# ============ CONFIG ============
SEED = 42
SEEDS_HARD = [42]                           # training seeds for the +hard-cases runs (Track A main table = seed 42)
DRIVE_DIR = 'cls'
STATE_NAME = 'state_v4_hardcases.pkl'       # NEW file: Track A's state_v4.pkl is never touched
CONDS = ['raw+hard', 'raw+hard+hn']       # hard cases; hard cases + hard negatives (extra short human snippets)
USE_BUET_NORMALIZER = True
NEARDUP_THRESHOLD = 0.80
MAX_TEST_AI = 1500
VAL_FRAC = 0.10
TARGET_FPR = 0.05
FOLDS = {
    'Gemini': ['Gemini'],
    'ChatGPT': ['ChatGPT'],
    'DeepSeek': ['DeepSeek'],
    'Grok-4 Fast': ['Grok-4 Fast'],
    'Others': ['Kimi K2.5', 'Claude AI', 'GLM 4.7', 'Grok-4.1 Fast', 'Qwen 3 Max', 'Copilot'],
}
EXPECT = {'Gemini': (6673, 741, 3000), 'ChatGPT': (8989, 997, 2192), 'DeepSeek': (10088, 1120, 972),
          'Grok-4 Fast': (10551, 1171, 458), 'Others': (10333, 1147, 700)}   # Track A fold sizes (train, val, test)
CLASSIC_ML = True                           # LR / NB / SVM / RF on char TF-IDF (CPU, minutes)
# top Track A transformers, in run order (each model finishes all 5 folds before the next starts)
# (model, mode, condition) in run order: the most important runs first, so a short session still gives the key comparison
TOP_RUNS = []; _X=[('banglabert', 'full', 'raw+hard'), ('banglabert', 'full', 'raw+hard+hn'),
            ('xlmr', 'full', 'raw+hard'), ('xlmr', 'full', 'raw+hard+hn'),
            ('muril', 'full', 'raw+hard'), ('banglabert', 'lora', 'raw+hard'), ('indicbert2', 'full', 'raw+hard')]
MAX_LEN, EPOCHS, BATCH = 256, 3, 16
LR_LORA, LR_FULL = 2e-4, 2e-5
N_BOOT = 1000
np.random.seed(SEED)


# ===== Drive + resume =====
try:
    raise ImportError('no colab')
    drive.mount('/content/drive')
except Exception as e:
    print('Google Drive not available -> saving to local disk only:', e)
    pass
os.makedirs(DRIVE_DIR, exist_ok=True)
STATE_PATH = f'{DRIVE_DIR}/{STATE_NAME}'
RESULTS, PRED = [], {}
if os.path.exists(STATE_PATH):
    _st = pd.read_pickle(STATE_PATH); RESULTS, PRED = _st['RESULTS'], _st['PRED']
    print(f'Resumed: {len(RESULTS)} result rows loaded from {STATE_PATH}')
else:
    print('Fresh start: no saved hard-case state in', DRIVE_DIR)

def save_state():
    pd.to_pickle({'RESULTS': RESULTS, 'PRED': PRED}, STATE_PATH + '.tmp')
    os.replace(STATE_PATH + '.tmp', STATE_PATH)
    pd.DataFrame(RESULTS).to_csv(f'{DRIVE_DIR}/results_hardcases.csv', index=False)


import shutil
def find_or_upload(name):
    for p in [f'/content/{name}', f'{DRIVE_DIR}/{name}']:
        if os.path.exists(p): return p
    from google.colab import files
    print(f'{name} not found -> please upload it now'); up = files.upload()
    assert name in up, f'please upload {name}'
    shutil.copy(name, f'{DRIVE_DIR}/{name}'); return f'{DRIVE_DIR}/{name}'

ALL = pd.read_csv(find_or_upload('bangla_clean_v4.csv')).reset_index(drop=True)
assert len(ALL) == 14114, f'expected 14114 rows, got {len(ALL)}'
HARD = pd.read_csv(find_or_upload('hardcases_v4.csv'))
assert len(HARD) == 2570, f'expected 2570 hard-case pairs, got {len(HARD)}'

NORM = lambda s: re.sub(r'\s+', ' ', str(s)).strip()
if USE_BUET_NORMALIZER:
    try:
        import emoji, regex
        if not hasattr(emoji, 'get_emoji_regexp'):      # newer emoji versions dropped this; the BUET normalizer needs it
            _E = sorted(emoji.EMOJI_DATA, key=len, reverse=True)
            emoji.get_emoji_regexp = lambda: regex.compile('(' + '|'.join(regex.escape(x) for x in _E) + ')')
        from normalizer import normalize as buet_normalize
        NORM = lambda s: re.sub(r'\s+', ' ', buet_normalize(str(s))).strip()
        print('BUET normalizer applied to every text')
    except Exception as e:
        print('!! BUET normalizer not available (fold check below will tell if this matters):', e)
ALL['text'] = ALL.text.map(NORM)
HARD['human_snippet'] = HARD.human_snippet.map(NORM); HARD['paraphrase'] = HARD.paraphrase.map(NORM)
ALL['word_count'] = ALL.text.str.split().str.len()
df = ALL[ALL.subset == 'main'].copy(); para = ALL[ALL.subset == 'paraphrase'].copy()
print('main:', len(df), '| paraphrase:', len(para), '| hard-case pairs:', len(HARD), HARD.method.value_counts().to_dict())


from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True).fit_transform(ALL.text)
n = X.shape[0]; R, C = [], []
for s in range(0, n, 500):
    sim = (X[s:s + 500] @ X.T).toarray()
    r, c = np.where(sim >= NEARDUP_THRESHOLD); k = (r + s) != c
    R.append(r[k] + s); C.append(c[k])
R, C = np.concatenate(R), np.concatenate(C)
_, ALL['cluster'] = connected_components(csr_matrix((np.ones(len(R)), (R, C)), shape=(n, n)), directed=False)
df['cluster'] = ALL.loc[df.index, 'cluster']; para['cluster'] = ALL.loc[para.index, 'cluster']
size = df.groupby('cluster').text.transform('size'); mixed = df.groupby('cluster').label.transform('nunique') > 1
PARA_CLUSTERS = set(para.cluster)
print(f'main rows in a multi-row cluster: {(size > 1).sum()} ({(size > 1).mean():.1%}) | in a human+AI cluster: {mixed.sum()} '
      f'| main rows sharing a cluster with a paraphrase row (removed from training): {df.cluster.isin(PARA_CLUSTERS).sum()}')

def take_clusters(rows, target, rng):
    sizes = rows.groupby('cluster').size(); order = sizes.index.to_numpy().copy(); rng.shuffle(order)
    chosen, tot = [], 0
    for c in order:
        if tot >= target: break
        chosen.append(c); tot += sizes[c]
    return rows[rows.cluster.isin(chosen)]

def make_fold(df, holdout_gens, seed=SEED):
    rng = np.random.RandomState(seed)
    ai_all = df[(df.label == 1) & df.generator.isin(holdout_gens)]
    ai_test = take_clusters(ai_all, MAX_TEST_AI, rng) if len(ai_all) > MAX_TEST_AI else ai_all
    hu_test = take_clusters(df[df.label == 0], len(ai_test), rng)
    test = pd.concat([ai_test, hu_test])
    rest = df.drop(ai_all.index).drop(hu_test.index)          # unused held-out-generator texts are never trained on
    bad = rest.cluster.isin(set(test.cluster)) | rest.cluster.isin(PARA_CLUSTERS)
    rest = rest[~bad]
    val = pd.concat([take_clusters(rest[rest.label == l], int(VAL_FRAC * (rest.label == l).sum()), rng) for l in (0, 1)])
    train = rest.drop(val.index)
    return train.copy(), val.copy(), test.copy(), int(bad.sum())

FOLD_CACHE = {f: make_fold(df, g) for f, g in FOLDS.items()}
for f, (tr, va, te, dropped) in FOLD_CACHE.items():
    print(f'{f:12s} train={len(tr):5d} (AI {int(tr.label.sum())}, human {int((tr.label == 0).sum())}) val={len(va):4d} '
          f'test={len(te):5d} (AI {int(te.label.sum())}) | train rows dropped for near-dup leakage: {dropped}')
    assert not set(tr.cluster) & set(te.cluster) and not set(va.cluster) & set(te.cluster)
    assert (len(tr), len(va), len(te)) == EXPECT[f], f'fold {f} differs from Track A {EXPECT[f]}: stop, results would not be comparable'
print('All 5 folds are identical to Track A.')

def snippet(t):                       # whole sentences until 50-90 words (same cut as the hard-case snippets)
    acc, n = [], 0
    for sn in re.split(r'(?<=[।?!])\s+', str(t)):
        acc.append(sn); n += len(sn.split())
        if n >= 50: break
    return ' '.join(' '.join(acc).split()[:90]) if n >= 50 else None

def with_hard(train, fold, hn=False):
    k = HARD[HARD.v4_row.isin(train.index)]
    if fold == 'Gemini': k = k[k.method != 'gemini_para']
    ai = pd.DataFrame({'text': k.paraphrase.values, 'label': 1})
    hu_txt = list(k.human_snippet.values); n_hn = 0
    if hn:
        hum = train[(train.label == 0) & ~train.index.isin(set(k.v4_row))]
        sn = hum.text.map(snippet).dropna(); sn = sn.sample(n=min(len(k), len(sn)), random_state=SEED)
        hu_txt += list(sn.values); n_hn = len(sn)
    hu = pd.DataFrame({'text': hu_txt, 'label': 0})
    return pd.concat([train[['text', 'label']], ai, hu], ignore_index=True).sample(frac=1, random_state=SEED), len(k), n_hn

TRAIN = {}
for f in FOLDS:
    tr, va, te, _ = FOLD_CACHE[f]
    TRAIN[(f, 'raw+hard')], n, _ = with_hard(tr, f)
    TRAIN[(f, 'raw+hard+hn')], _, m = with_hard(tr, f, hn=True)
    print(f'{f:12s} train {len(tr)} + {n} pairs = {len(TRAIN[(f, "raw+hard")])} | + {m} hard negatives = {len(TRAIN[(f, "raw+hard+hn")])}')


from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support, average_precision_score,
                             roc_curve, confusion_matrix)

def evaluate(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    out = dict(acc=accuracy_score(y, pred), macro_f1=f1.mean(), human_f1=f1[0], ai_prec=pr[1], ai_rec=rc[1], ai_f1=f1[1],
               fpr=float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)))
    if len(np.unique(y)) == 2:
        out.update(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))
        fpr, tpr, _ = roc_curve(y, p); out['tpr_at_5fpr_oracle'] = float(np.interp(TARGET_FPR, fpr, tpr))
    return out

def bootstrap_ci(y, p, n=N_BOOT, seed=SEED):
    rng = np.random.RandomState(seed); idx = np.arange(len(y)); f1s, aucs = [], []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2: continue
        f1s.append(f1_score(y[s], (p[s] >= .5).astype(int), average='macro')); aucs.append(roc_auc_score(y[s], p[s]))
    lo_f, hi_f = np.percentile(f1s, [2.5, 97.5]); lo_a, hi_a = np.percentile(aucs, [2.5, 97.5])
    return dict(macro_f1_lo=lo_f, macro_f1_hi=hi_f, roc_auc_lo=lo_a, roc_auc_hi=hi_a)

def key(fold, model, cond, seed, split): return (fold, model, cond, seed, split)

def record(fold, model, cond, seed, test, prob, val=None, val_prob=None, para_prob=None, **extra):
    y, p = test.label.values, np.asarray(prob)
    row = dict(fold=fold, model=model, cond=cond, seed=seed, split='test', n_test=len(test), **evaluate(y, p),
               **bootstrap_ci(y, p), **extra)
    if val is not None:                                   # threshold picked on validation humans only
        thr = float(np.quantile(np.asarray(val_prob)[val.label.values == 0], 1 - TARGET_FPR))
        m = evaluate(y, p, thr)
        row.update(val_thr=thr, test_fpr_at_val_thr=m['fpr'], test_tpr_at_val_thr=m['ai_rec'], macro_f1_at_val_thr=m['macro_f1'])
        PRED[key(fold, model, cond, seed, 'val')] = pd.DataFrame({'y': val.label.values, 'prob': val_prob}, index=val.index)
    RESULTS.append(row)
    PRED[key(fold, model, cond, seed, 'test')] = pd.DataFrame({'y': y, 'prob': p}, index=test.index)
    if para_prob is not None:
        RESULTS.append(dict(fold=fold, model=model, cond=cond, seed=seed, split='paraphrase', n_test=len(para),
                            **evaluate(para.label.values, np.asarray(para_prob)), **extra))
        PRED[key(fold, model, cond, seed, 'paraphrase')] = pd.DataFrame({'y': para.label.values, 'prob': para_prob}, index=para.index)
    save_state()



from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
CLASSIC = {
    'LR+TF-IDF': lambda: LogisticRegression(max_iter=1000, class_weight='balanced'),
    'NB+TF-IDF': lambda: MultinomialNB(alpha=0.1),
    'SVM+TF-IDF': lambda: CalibratedClassifierCV(LinearSVC(C=0.5, class_weight='balanced'), cv=3),
    'RF+TF-IDF': lambda: RandomForestClassifier(n_estimators=300, max_features='sqrt', min_samples_leaf=2,
                                                class_weight='balanced_subsample', n_jobs=-1, random_state=SEED),
}
def run_classic(make, train, sets):
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), min_df=2, max_features=50000)
    clf = make().fit(vec.fit_transform(train.text), train.label)
    return [clf.predict_proba(vec.transform(d.text))[:, 1] for d in sets]

if CLASSIC_ML:
    t0 = time.time()
    for cond in CONDS:
        for name, make in CLASSIC.items():
            for fold in FOLDS:
                if key(fold, name, cond, SEED, 'test') in PRED: continue
                tr, va, te, _ = FOLD_CACHE[fold]; trh = TRAIN[(fold, cond)]
                p_te, p_va, p_pa = run_classic(make, trh, [te, va, para])
                record(fold, name, cond, SEED, te, p_te, va, p_va, p_pa, n_train=len(trh))
            print(f'{name:11s} {cond} done ({time.time() - t0:.0f}s)', flush=True)


res = pd.DataFrame(RESULTS)
cols = {'macro_f1': 'F1', 'roc_auc': 'AUC', 'ai_rec': 'caught', 'fpr': 'false_alarm', 'tpr_at_5fpr_oracle': 'caught@5%FPR'}
def summary(r, tag):
    r = r[r.seed == SEED]
    te = r[r.split == 'test'].groupby('model').macro_f1.mean().rename('test_F1')
    pa = r[r.split == 'paraphrase'].groupby('model')[list(cols)].mean().rename(columns=lambda c: 'para_' + cols[c])
    n = r[r.split == 'test'].groupby('model').size().rename('folds')
    return pd.concat([n, te, pa], axis=1).add_prefix(tag + ':')
try:
    a = pd.read_csv(find_or_upload('results_v4.csv'))
    a = a[(a.cond == 'raw') & a.model.isin(res.model.unique())]
    out = pd.concat([summary(a, 'A')] + [summary(res[res.cond == c], c.replace('raw+', '')) for c in CONDS], axis=1)
except Exception as e:
    print('Track A results_v4.csv not available, showing hard-case runs only:', e); out = pd.concat([summary(res[res.cond == c], c.replace('raw+', '')) for c in CONDS], axis=1)
out.to_csv(f'{DRIVE_DIR}/hardcases_comparison.csv')
print(out.round(3).T.to_string())


try:
    from google.colab import files
    for f in ['results_hardcases.csv', 'hardcases_comparison.csv']:
        if os.path.exists(f'{DRIVE_DIR}/{f}'): files.download(f'{DRIVE_DIR}/{f}')
except Exception as e:
    print('download from Drive instead:', e)
