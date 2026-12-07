# Track B (paraphrase-aware detector): proposed detector and 1 MB CNN re-run on the cleaned v4 dataset, with EXACTLY the Track A v4 protocol
# (same data loading + BUET normalizer, same near-duplicate clusters, same 5 folds incl. validation split, same metrics,
#  same validation-threshold rule, same ChatGPT paraphrase test set), so they sit in one table with the 13 v4 baselines.
# Version 2 (5 Dec 2026): same experiment, plus CNN seeds 42/43/44, a 'final' job that trains B on all v4 data for the demo,
# a hard stop if the folds do not match Track A, and configurable input/output folders (IN / OUT env vars).
# Models (run as:  python v4_trackb_run.py <job> <gpu> [runs, e.g. D42,A42 | cnn seeds e.g. 42,43,44]):
#   job 'bert' : BanglaBERT, mean pooling, our training loop (3 epochs, lr 2e-5, batch 32, 256 tokens):
#                A = cross-entropy only (our-loop baseline)   B = + hard-case paraphrases   D = + hard cases + contrastive (proposed)
#                head score and kNN score (k = 20); seeds 42, 43, 44
#   job 'cnn'  : char-CNN from scratch (1 MB), plain and + hard cases, seed 42
# Hard-case pairs come from the 14,133-text data; each is mapped to its v4 row and used only when that human text is in the
# fold's TRAINING set (never validation, test or the paraphrase set). Gemini paraphrases are dropped in the Gemini fold.
import os, sys, re, glob, json, time, math, gzip, base64, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
JOB, GPU = sys.argv[1], sys.argv[2]
TAG = JOB + ('_' + sys.argv[3].replace(',', '-') if len(sys.argv) > 3 else '')
os.environ['CUDA_VISIBLE_DEVICES'] = GPU
import torch, torch.nn as nn, torch.nn.functional as Fn
if os.environ.get('THREADS'): torch.set_num_threads(int(os.environ['THREADS']))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support, average_precision_score,
                             roc_auc_score, roc_curve)
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
IN = os.environ.get('IN', '/kaggle/input'); OUT = os.environ.get('OUT', '/kaggle/working'); T0 = time.time(); SMOKE = os.environ.get('SMOKE') == '1'
def log(*a): print(f'[{JOB} {(time.time() - T0) / 60:.0f}m]', *a, flush=True)
# ---------------- Track A v4 settings (copied) ----------------
SEED, NEARDUP_THRESHOLD, MAX_TEST_AI, VAL_FRAC, TARGET_FPR, N_BOOT = 42, 0.80, 1500, 0.10, 0.05, 1000
FOLDS = {'Gemini': ['Gemini'], 'ChatGPT': ['ChatGPT'], 'DeepSeek': ['DeepSeek'], 'Grok-4 Fast': ['Grok-4 Fast'],
         'Others': ['Kimi K2.5', 'Claude AI', 'GLM 4.7', 'Grok-4.1 Fast', 'Qwen 3 Max', 'Copilot']}
EXPECT = {'Gemini': (6673, 741, 3000), 'ChatGPT': (8989, 997, 2192), 'DeepSeek': (10088, 1120, 972),
          'Grok-4 Fast': (10551, 1171, 458), 'Others': (10333, 1147, 700)}          # Track A printout (train, val, test)
ALL = pd.read_csv(sorted(glob.glob(f'{IN}/**/bangla_clean_v4.csv', recursive=True))[0]).reset_index(drop=True)
assert len(ALL) == 14114, len(ALL)
try:
    import emoji, regex
    if not hasattr(emoji, 'get_emoji_regexp'):      # newer emoji versions dropped this; the BUET normalizer needs it
        _E = sorted(emoji.EMOJI_DATA, key=len, reverse=True)
        emoji.get_emoji_regexp = lambda: regex.compile('(' + '|'.join(regex.escape(x) for x in _E) + ')')
    from normalizer import normalize as buet_normalize
    NORM = lambda s: re.sub(r'\s+', ' ', buet_normalize(str(s))).strip()
    ALL['text'] = ALL.text.map(NORM); log('BUET normalizer applied')
except Exception as e:
    NORM = lambda s: re.sub(r'\s+', ' ', str(s)).strip(); log('!! BUET normalizer NOT available:', e)
ALL['word_count'] = ALL.text.str.split().str.len()
df = ALL[ALL.subset == 'main'].copy(); para = ALL[ALL.subset == 'paraphrase'].copy()
X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True).fit_transform(ALL.text)
n = X.shape[0]; R, C = [], []
for s in range(0, n, 500):
    sim = (X[s:s + 500] @ X.T).toarray(); r, c = np.where(sim >= NEARDUP_THRESHOLD); k = (r + s) != c
    R.append(r[k] + s); C.append(c[k])
R, C = np.concatenate(R), np.concatenate(C)
_, ALL['cluster'] = connected_components(csr_matrix((np.ones(len(R)), (R, C)), shape=(n, n)), directed=False)
df['cluster'] = ALL.loc[df.index, 'cluster']; para['cluster'] = ALL.loc[para.index, 'cluster']; PARA_CLUSTERS = set(para.cluster)
del X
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
    test = pd.concat([ai_test, hu_test]); rest = df.drop(ai_all.index).drop(hu_test.index)
    bad = rest.cluster.isin(set(test.cluster)) | rest.cluster.isin(PARA_CLUSTERS); rest = rest[~bad]
    val = pd.concat([take_clusters(rest[rest.label == l], int(VAL_FRAC * (rest.label == l).sum()), rng) for l in (0, 1)])
    return rest.drop(val.index).copy(), val.copy(), test.copy()
FOLD = {f: make_fold(df, g) for f, g in FOLDS.items()}
for f, (tr, va, te) in FOLD.items():
    ok = (len(tr), len(va), len(te)) == EXPECT[f]
    log(f'{f:12s} train {len(tr)} val {len(va)} test {len(te)}', 'same as Track A' if ok else f'!! Track A had {EXPECT[f]}')
    if not SMOKE: assert ok, f'fold {f} differs from Track A: stop (results would not be comparable)'
# ---------------- hard-case pairs mapped to v4 rows ----------------
AUG = pd.read_csv(sorted(glob.glob(f'{IN}/**/hardcase_pairs_all.csv', recursive=True))[0]); AUG = AUG[AUG.ok].copy()
dk, dv = gzip.decompress(base64.b64decode(open(f'{OUT}/augmap.b64').read())).decode().split('|')
ks = np.cumsum([int(x) for x in dk.split()]); MAP = {int(k): int(k) + int(v) for k, v in zip(ks, dv.split())}
AUG['v4_row'] = AUG.src_row.map(MAP); AUG = AUG.dropna(subset=['v4_row']); AUG['v4_row'] = AUG.v4_row.astype(int)
AUG['paraphrase'] = AUG.paraphrase.map(NORM); AUG['human_snippet'] = AUG.human_snippet.map(NORM)
log('hard-case pairs mapped to v4:', len(AUG), AUG.method.value_counts().to_dict())
def with_aug(train, fold):
    k = AUG[AUG.v4_row.isin(train.index)]
    if fold == 'Gemini': k = k[k.method != 'gemini_para']
    ai = pd.DataFrame({'text': k.paraphrase.values, 'label': 1, 'generator': ('aug_' + k.method).values})
    hu = pd.DataFrame({'text': k.human_snippet.values, 'label': 0, 'generator': 'Human'})
    log(f'  {fold}: + {len(k)} hard-case pairs')
    return pd.concat([train[['text', 'label', 'generator']], ai, hu], ignore_index=True).sample(frac=1, random_state=42)
# ---------------- metrics (Track A v4, copied) ----------------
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
RESULTS, PRED = [], {}
_RF, _PF = f'{OUT}/results_v4_proposed_{TAG}.csv', f'{OUT}/pred_v4_proposed_{TAG}.pkl'
if os.environ.get('RESUME') == '1' and os.path.exists(_RF) and os.path.exists(_PF):   # continue a run that was cut off
    RESULTS = pd.read_csv(_RF).to_dict('records'); PRED = pd.read_pickle(_PF)
DONE = {(r['fold'], r['model'], int(r['seed'])) for r in RESULTS if r['split'] == 'paraphrase'}
def record(fold, model, seed, test, prob, val, val_prob, para_prob, **extra):
    y, p = test.label.values, np.asarray(prob)
    row = dict(fold=fold, model=model, cond='raw', seed=seed, split='test', n_test=len(test), **evaluate(y, p), **bootstrap_ci(y, p), **extra)
    thr = float(np.quantile(np.asarray(val_prob)[val.label.values == 0], 1 - TARGET_FPR)); m = evaluate(y, p, thr)
    row.update(val_thr=thr, test_fpr_at_val_thr=m['fpr'], test_tpr_at_val_thr=m['ai_rec'], macro_f1_at_val_thr=m['macro_f1'])
    RESULTS.append(row)
    RESULTS.append(dict(fold=fold, model=model, cond='raw', seed=seed, split='paraphrase', n_test=len(para),
                        **evaluate(para.label.values, np.asarray(para_prob)), **extra))
    for split, d, pp in [('test', test, p), ('val', val, val_prob), ('paraphrase', para, para_prob)]:
        PRED[(fold, model, 'raw', seed, split)] = pd.DataFrame({'y': d.label.values, 'prob': np.asarray(pp)}, index=d.index)
    pd.DataFrame(RESULTS).to_csv(f'{OUT}/results_v4_proposed_{TAG}.csv', index=False); pd.to_pickle(PRED, f'{OUT}/pred_v4_proposed_{TAG}.pkl')
    log(f'{model} seed {seed} {fold}: test macro-F1 {row["macro_f1"]:.3f} AUC {row["roc_auc"]:.3f} | paraphrase macro-F1 {RESULTS[-1]["macro_f1"]:.3f} AI caught {RESULTS[-1]["ai_rec"]:.3f}')
FOLD_LIST = list(FOLD) if not SMOKE else ['Grok-4 Fast']
# ================= job: BanglaBERT (our loop) =================
if JOB == 'bert':
    from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
    from transformers.utils import logging as hl; hl.set_verbosity_error()
    CK = 'csebuetnlp/banglabert'; DEV = 'cuda'
    CFG = {'A': (False, False), 'B': (True, False), 'D': (True, True)}
    NAME = {'A': 'BanglaBERT mean-pool CE (our loop)', 'B': 'BanglaBERT + hard cases', 'D': 'Proposed D (hard cases + contrastive)'}
    class Enc(nn.Module):
        def __init__(s):
            super().__init__(); s.b = AutoModel.from_pretrained(CK); s.head = nn.Linear(s.b.config.hidden_size, 2)
        def forward(s, ids, am):
            h = s.b(input_ids=ids, attention_mask=am).last_hidden_state; m = am.unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1); return e, s.head(e)
    def supcon(z, y, t=0.1):
        z = Fn.normalize(z.float(), dim=-1); sim = z @ z.T / t; nn_ = len(y); eye = torch.eye(nn_, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(eye, -1e9); logp = sim - torch.logsumexp(sim, 1, keepdim=True)
        pos = (y[:, None] == y[None, :]) & ~eye; cnt = pos.sum(1); ok = cnt > 0
        if ok.sum() == 0: return z.sum() * 0
        return (-(logp * pos).sum(1)[ok] / cnt[ok]).mean()
    def embed(model, tok, texts, bs=64):
        model.eval(); E, P = [], []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                x = tok(texts[i:i + bs], truncation=True, max_length=256, padding=True, return_tensors='pt').to(DEV)
                with torch.autocast('cuda', dtype=torch.float16): e, lg = model(x['input_ids'], x['attention_mask'])
                E.append(Fn.normalize(e.float(), dim=-1).cpu()); P.append(torch.softmax(lg.float(), -1)[:, 1].cpu())
        return torch.cat(E), torch.cat(P).numpy()
    def knn_score(Eq, Edb, ydb, k=20, t=0.05):
        out = []
        for i in range(0, len(Eq), 2048):
            v, ix = (Eq[i:i + 2048] @ Edb.T).topk(k, dim=1); w = torch.softmax(v / t, 1); out.append((w * ydb[ix].float()).sum(1))
        return torch.cat(out).numpy()
    def run(var, seed, fold):
        tr, va, te = FOLD[fold]; use_aug, use_con = CFG[var]
        train = with_aug(tr, fold) if use_aug else tr[['text', 'label', 'generator']].sample(frac=1, random_state=42)
        if SMOKE: train = train.head(400)
        torch.manual_seed(seed); np.random.seed(seed)
        tok = AutoTokenizer.from_pretrained(CK); model = Enc().to(DEV)
        gens = {g: i for i, g in enumerate(sorted(train.generator.unique()))}
        Xt, Y, G = list(train.text), torch.tensor(train.label.values), torch.tensor(train.generator.map(gens).values)
        BS, EP = 32, 3; steps = EP * math.ceil(len(Xt) / BS)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01); sch = get_linear_schedule_with_warmup(opt, 100, steps)
        scaler = torch.cuda.amp.GradScaler(); t0 = time.time(); model.train()
        for ep in range(EP):
            perm = torch.randperm(len(Xt))
            for j in range(0, len(Xt), BS):
                b = perm[j:j + BS]; x = tok([Xt[k] for k in b], truncation=True, max_length=256, padding=True, return_tensors='pt').to(DEV)
                y, g = Y[b].to(DEV), G[b].to(DEV)
                with torch.autocast('cuda', dtype=torch.float16): e, lg = model(x['input_ids'], x['attention_mask'])
                loss = Fn.cross_entropy(lg.float(), y)
                if use_con: loss = loss + 0.5 * supcon(e, g) + 0.5 * supcon(e, y)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            model.train()
        secs = round(time.time() - t0)
        Edb, _ = embed(model, tok, Xt)
        sets = {}
        for name, d in [('val', va), ('test', te), ('para', para)]: sets[name] = embed(model, tok, list(d.text))
        extra = dict(n_train=len(train), train_secs=secs, trainable_pct=100.0, max_len=256)
        record(fold, NAME[var], seed, te, sets['test'][1], va, sets['val'][1], sets['para'][1], **extra)
        record(fold, NAME[var] + ' [kNN]', seed, te, knn_score(sets['test'][0], Edb, Y), va, knn_score(sets['val'][0], Edb, Y),
               knn_score(sets['para'][0], Edb, Y), **extra)
        del model; torch.cuda.empty_cache()
    ORDER = [('D', 42), ('A', 42), ('B', 42), ('D', 43), ('D', 44), ('A', 43), ('A', 44), ('B', 43), ('B', 44)]
    if len(sys.argv) > 3: ORDER = [(x[0], int(x[1:])) for x in sys.argv[3].split(',')]
    if SMOKE: ORDER = [('D', 42)]
    for var, seed in ORDER:
        for fold in FOLD_LIST: run(var, seed, fold)
# ================= job: char-CNN from scratch =================
if JOB in ('cnn', 'abl', 'ext'):
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; L = 1200
    class CNN(nn.Module):
        def __init__(s, V, E=64, C=128):
            super().__init__(); s.emb = nn.Embedding(V, E, padding_idx=0)
            s.convs = nn.ModuleList([nn.Conv1d(E, C, k, padding=k // 2) for k in (3, 5, 7)])
            s.conv2 = nn.ModuleList([nn.Conv1d(C, C, 3, padding=1) for _ in range(3)])
            s.drop = nn.Dropout(0.3); s.out = nn.Linear(6 * C, 2)
        def forward(s, x):
            m = (x > 0).unsqueeze(1).float(); h = s.emb(x).transpose(1, 2); feats = []
            for c1, c2 in zip(s.convs, s.conv2):
                z = Fn.relu(c2(Fn.max_pool1d(Fn.relu(c1(h)), 2))); mm = Fn.max_pool1d(m, 2)[:, :, :z.shape[2]]
                feats += [(z * mm).sum(2) / mm.sum(2).clamp(min=1), (z - (1 - mm) * 1e4).max(2).values]
            return s.out(s.drop(torch.cat(feats, 1)))
    def encode(texts, vocab, train=False):
        Xc = np.zeros((len(texts), L), dtype=np.int64)
        for i, t in enumerate(texts):
            t = str(t)
            if train and len(t) > L: st = np.random.randint(0, len(t) - L + 1); t = t[st:st + L]
            ids = [vocab.get(c, 1) for c in t[:L]]; Xc[i, :len(ids)] = ids
        return torch.tensor(Xc)
    def predict(model, texts, vocab, bs=256):
        Xc = encode(list(texts), vocab); model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(Xc), bs): out.append(torch.softmax(model(Xc[i:i + bs].to(DEV)), 1)[:, 1].cpu())
        return torch.cat(out).numpy()
    def train_cnn(trt, y, vat, yva, epochs=1 if SMOKE else 6, seed=42):
        torch.manual_seed(seed); np.random.seed(seed)
        cnt = pd.Series(list(''.join(trt))).value_counts(); vocab = {c: i + 2 for i, c in enumerate(cnt[cnt >= 5].index)}
        model = CNN(len(vocab) + 2).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        y = torch.tensor(np.asarray(y)); w = torch.tensor([len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())]).float().to(DEV)
        best, state = -1, None
        for ep in range(epochs):
            model.train(); Xc = encode(trt, vocab, train=True); perm = torch.randperm(len(y))
            for j in range(0, len(y), 64):
                b = perm[j:j + 64]; loss = Fn.cross_entropy(model(Xc[b].to(DEV)), y[b].to(DEV), weight=w); opt.zero_grad(); loss.backward(); opt.step()
            f1 = evaluate(np.asarray(yva), predict(model, vat, vocab))['macro_f1']      # best epoch on the fold's validation split
            if f1 > best: best, state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state); return model, vocab
if JOB == 'cnn':
    CNN_SEEDS = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [42]
    for cseed in CNN_SEEDS:
        for name, use_aug in [('Char-CNN from scratch (1 MB)', False), ('Char-CNN from scratch + hard cases', True)]:
            for fold in FOLD_LIST:
                if (fold, name, cseed) in DONE: log(f'skip {name} seed {cseed} {fold} (already done)'); continue
                tr, va, te = FOLD[fold]
                d = with_aug(tr, fold) if use_aug else tr[['text', 'label']]
                t0 = time.time(); model, vocab = train_cnn(list(d.text.astype(str)), d.label.values, list(va.text), va.label.values, seed=cseed)
                record(fold, name, cseed, te, predict(model, te.text, vocab), va, predict(model, va.text, vocab), predict(model, para.text, vocab),
                       n_train=len(d), train_secs=round(time.time() - t0), trainable_pct=100.0, max_len=L)
# ================= job: CNN ablations (hard-case source / amount, grapheme input), seed 42 =================
if JOB == 'abl':
    import regex as _re
    CONDS = sys.argv[3].split(',')
    def allowed(train, fold):
        k = AUG[AUG.v4_row.isin(train.index)]
        return k[k.method != 'gemini_para'] if fold == 'Gemini' else k
    cnt = {f: allowed(FOLD[f][0], f).method.value_counts().to_dict() for f in FOLD_LIST}
    log('hard-case pairs per fold and source:', cnt)
    NCAP = min(v for f in cnt for v in cnt[f].values()); log('equal-size cap for the source comparison:', NCAP)
    NAMES = {'S_bt5': f'CNN + hard cases: BanglaT5 only ({NCAP} pairs)', 'S_bt': f'CNN + hard cases: back-translation only ({NCAP} pairs)',
             'S_gem': f'CNN + hard cases: Gemini only ({NCAP} pairs)', 'S_mix': f'CNN + hard cases: mixed ({NCAP} pairs)',
             'F25': 'CNN + hard cases: 25% of pairs', 'F50': 'CNN + hard cases: 50% of pairs',
             'G0': 'Grapheme-CNN (plain)', 'G1': 'Grapheme-CNN + hard cases', 'HN': 'CNN + hard cases + hard negatives'}
    def snippet(t):                                              # same cut as the hard-case snippets: whole sentences until 50-90 words
        acc, n = [], 0
        for sn in re.split(r'(?<=[।?!])\s+', str(t)):
            acc.append(sn); n += len(sn.split())
            if n >= 50: break
        return ' '.join(' '.join(acc).split()[:90]) if n >= 50 else None
    def pick(train, fold, cond):
        if cond == 'G0': return train[['text', 'label']], 0
        k = allowed(train, fold)
        if cond.startswith('S_'):
            m = {'S_bt5': 'banglat5_para', 'S_bt': 'backtranslation', 'S_gem': 'gemini_para'}.get(cond)
            if m: k = k[k.method == m]
            if len(k) == 0: return None, 0
            k = k.sample(n=min(NCAP, len(k)), random_state=42)
        elif cond in ('F25', 'F50'): k = k.sample(frac=int(cond[1:]) / 100, random_state=42)
        if cond == 'HN':                                         # extra short HUMAN snippets (label human) from other training humans
            hum = train[(train.label == 0) & ~train.index.isin(set(k.v4_row))]
            sn = hum.text.map(snippet).dropna(); sn = sn.sample(n=min(len(k), len(sn)), random_state=42)
            log(f'  {fold}: + {len(sn)} hard negatives (short human snippets)')
            ai = pd.DataFrame({'text': k.paraphrase.values, 'label': 1}); hu = pd.DataFrame({'text': list(k.human_snippet.values) + list(sn.values), 'label': 0})
            return pd.concat([train[['text', 'label']], ai, hu], ignore_index=True).sample(frac=1, random_state=42), len(k)
        ai = pd.DataFrame({'text': k.paraphrase.values, 'label': 1}); hu = pd.DataFrame({'text': k.human_snippet.values, 'label': 0})
        return pd.concat([train[['text', 'label']], ai, hu], ignore_index=True).sample(frac=1, random_state=42), len(k)
    GL = 800                                                     # graphemes per text (about 1,200 characters)
    def gsplit(t): return _re.findall(r'\X', str(t))
    def encode_g(seqs, vocab, train=False):
        Xc = np.zeros((len(seqs), GL), dtype=np.int64)
        for i, q in enumerate(seqs):
            if train and len(q) > GL: st = np.random.randint(0, len(q) - GL + 1); q = q[st:st + GL]
            ids = [vocab.get(c, 1) for c in q[:GL]]; Xc[i, :len(ids)] = ids
        return torch.tensor(Xc)
    def train_any(trt, y, vat, yva, seed, graph):
        torch.manual_seed(seed); np.random.seed(seed)
        if graph:
            trs, vas = [gsplit(t) for t in trt], [gsplit(t) for t in vat]; cn = pd.Series([g for q in trs for g in q]).value_counts(); enc = encode_g
        else:
            trs, vas = list(trt), list(vat); cn = pd.Series(list(''.join(trt))).value_counts(); enc = encode
        vocab = {c: i + 2 for i, c in enumerate(cn[cn >= 5].index)}
        model = CNN(len(vocab) + 2).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        y = torch.tensor(np.asarray(y)); w = torch.tensor([len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())]).float().to(DEV)
        def pred(seqs):
            Xc = enc(seqs, vocab); model.eval(); out = []
            with torch.no_grad():
                for i in range(0, len(Xc), 256): out.append(torch.softmax(model(Xc[i:i + 256].to(DEV)), 1)[:, 1].cpu())
            return torch.cat(out).numpy()
        best, state = -1, None
        for ep in range(1 if SMOKE else 6):
            model.train(); Xc = enc(trs, vocab, train=True); perm = torch.randperm(len(y))
            for j in range(0, len(y), 64):
                b = perm[j:j + 64]; loss = Fn.cross_entropy(model(Xc[b].to(DEV)), y[b].to(DEV), weight=w); opt.zero_grad(); loss.backward(); opt.step()
            f1 = evaluate(np.asarray(yva), pred(vas))['macro_f1']
            if f1 > best: best, state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state); npar = sum(p.numel() for p in model.parameters())
        return (lambda texts: pred([gsplit(t) for t in texts] if graph else list(texts))), npar
    NNEW = 0; SEEDA = int(os.environ.get('SEEDA', '42'))
    for cond in CONDS:
        name, graph = NAMES[cond], cond.startswith('G')
        for fold in FOLD_LIST:
            if (fold, name, SEEDA) in DONE: log(f'skip {name} {fold} (already done)'); continue
            tr, va, te = FOLD[fold]; d, npairs = pick(tr, fold, cond)
            if d is None: log(f'{name} {fold}: no pairs of this source allowed in this fold, skipped'); continue
            t0 = time.time(); predf, npar = train_any(list(d.text.astype(str)), d.label.values, list(va.text), va.label.values, SEEDA, graph)
            record(fold, name, SEEDA, te, predf(te.text), va, predf(va.text), predf(para.text), n_train=len(d), n_pairs=npairs, n_params=npar,
                   train_secs=round(time.time() - t0), trainable_pct=100.0, max_len=GL if graph else L)
            NNEW += 1
            if NNEW >= int(os.environ.get('MAXRUNS', '999')): log(f'stopping after {NNEW} runs (MAXRUNS); rerun to continue'); sys.exit(0)
# ================= job: external paraphrase test (Rupa & Roy 2026: human texts rewritten by 4 AIs) =================
if JOB == 'ext':
    E = pd.read_excel(os.environ['EXT']); E = E[E.Text.notna()].copy()
    E['text'] = E.Text.astype(str).map(NORM); E['label'] = (E.Label.str.strip() == 'AI').astype(int)
    E['rewriter'] = E.Source.str.strip().str.lower().map({'deepseek': 'DeepSeek', 'chatgpt': 'ChatGPT', 'gemini': 'Gemini', 'claude': 'Claude'}).fillna('Human')
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True).fit(pd.concat([ALL.text, E.text]))
    XA, XE = vec.transform(ALL.text), vec.transform(E.text); mx = np.zeros(len(E))
    for s0 in range(0, len(E), 500): mx[s0:s0 + 500] = (XE[s0:s0 + 500] @ XA.T).max(1).toarray().ravel()
    E['max_sim_ours'] = mx; bad = set(E.loc[E.max_sim_ours >= NEARDUP_THRESHOLD, 'Pair_ID'])
    log(f'external set: {len(E)} texts; {int((mx >= NEARDUP_THRESHOLD).sum())} texts are near-copies of our data -> {len(bad)} pairs dropped')
    E = E[~E.Pair_ID.isin(bad)].copy(); log('kept', len(E), E.rewriter.value_counts().to_dict())
    main = df[~df.cluster.isin(PARA_CLUSTERS)]
    va = take_clusters(main, int(len(main) * VAL_FRAC), np.random.RandomState(42)); tr = main.drop(va.index)
    eseed = int(sys.argv[3]) if len(sys.argv) > 3 else 42; k = AUG[AUG.v4_row.isin(tr.index)]
    log(f'train {len(tr)}, val {len(va)}, hard-case pairs {len(k)}, seed {eseed}')
    for name, use_aug in [('cnn_plain', False), ('cnn_hard', True)]:
        d = tr[['text', 'label']]
        if use_aug: d = pd.concat([d, pd.DataFrame({'text': k.paraphrase.values, 'label': 1}), pd.DataFrame({'text': k.human_snippet.values, 'label': 0})],
                                  ignore_index=True).sample(frac=1, random_state=42)
        model, vocab = train_cnn(list(d.text.astype(str)), d.label.values, list(va.text), va.label.values, seed=eseed)
        E[f'p_{name}'] = predict(model, E.text, vocab); m = evaluate(E.label.values, E[f'p_{name}'].values)
        log(f'{name}: external macro-F1 {m["macro_f1"]:.3f} AUC {m["roc_auc"]:.3f} AI caught {m["ai_rec"]:.3f} false alarms {m["fpr"]:.3f}')
        E.drop(columns=['Text']).to_csv(f'{OUT}/ext_scores_{eseed}.csv', index=False)
# ================= job: final B model on ALL v4 data (for the demo) =================
if JOB == 'final':
    from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
    from transformers.utils import logging as hl; hl.set_verbosity_error()
    CK = 'csebuetnlp/banglabert'; DEV = 'cuda'; SAVE = f'{OUT}/trackb_B_final'
    class Enc(nn.Module):
        def __init__(s):
            super().__init__(); s.b = AutoModel.from_pretrained(CK); s.head = nn.Linear(s.b.config.hidden_size, 2)
        def forward(s, ids, am):
            h = s.b(input_ids=ids, attention_mask=am).last_hidden_state; m = am.unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1); return e, s.head(e)
    main = df[~df.cluster.isin(PARA_CLUSTERS)]                       # all main texts except near-copies of the paraphrase set
    k = AUG[AUG.v4_row.isin(main.index)]
    train = pd.concat([main[['text', 'label']], pd.DataFrame({'text': k.paraphrase.values, 'label': 1}),
                       pd.DataFrame({'text': k.human_snippet.values, 'label': 0})], ignore_index=True).sample(frac=1, random_state=42)
    if SMOKE: train = train.head(400)
    log(f'final B: {len(main)} main texts + {len(k)} hard-case pairs = {len(train)} training texts')
    torch.manual_seed(42); np.random.seed(42); tok = AutoTokenizer.from_pretrained(CK); model = Enc().to(DEV)
    Xt, Y = list(train.text), torch.tensor(train.label.values); BS, EP = 32, 3; steps = EP * math.ceil(len(Xt) / BS)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01); sch = get_linear_schedule_with_warmup(opt, 100, steps)
    scaler = torch.cuda.amp.GradScaler(); model.train()
    for ep in range(EP):
        perm = torch.randperm(len(Xt))
        for j in range(0, len(Xt), BS):
            b = perm[j:j + BS]; x = tok([Xt[i] for i in b], truncation=True, max_length=256, padding=True, return_tensors='pt').to(DEV)
            with torch.autocast('cuda', dtype=torch.float16): e, lg = model(x['input_ids'], x['attention_mask'])
            loss = Fn.cross_entropy(lg.float(), Y[b].to(DEV)); opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        log(f'final B epoch {ep + 1} done')
    os.makedirs(SAVE, exist_ok=True); model.b.save_pretrained(SAVE); tok.save_pretrained(SAVE)
    torch.save(model.head.state_dict(), f'{SAVE}/classifier_head.pt')
    json.dump({'name': 'BanglaBERT + hard cases (Track B, model B)', 'base': CK, 'pooling': 'mean', 'max_length': 256, 'threshold': 0.5,
               'training': f'all v4 main texts except paraphrase-set near-copies ({len(main)}) + {len(k)} hard-case pairs; 3 epochs, lr 2e-5, batch 32, seed 42, no contrastive loss',
               'normalizer': 'csebuetnlp BUET normalizer'}, open(f'{SAVE}/detector_config.json', 'w'), indent=1)
    log('final model saved to', SAVE)
log('DONE')
