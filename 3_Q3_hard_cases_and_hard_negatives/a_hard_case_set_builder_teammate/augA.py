# ===== STEP A: build the hard-case paraphrase set (no ChatGPT, so the ChatGPT fold stays unseen) =====
# Source: human texts (cut to ~50-90 words, the length of the hard ChatGPT paraphrases).
# Methods: (1) BanglaT5 paraphrase model, (2) back-translation bn->en->bn with BanglaT5 NMT, (3) Gemini paraphrase.
# Each AI paraphrase is paired with its human snippet (label 0), so the model sees the same content written both ways.
import os, re, json, time, glob, threading, urllib.request, urllib.error, unicodedata, numpy as np, pandas as pd, torch, regex
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from concurrent.futures import ThreadPoolExecutor
from rapidfuzz.distance import Levenshtein
SEED = 42; rng = np.random.RandomState(SEED); DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
N_T5, N_BT, N_GEM = 1000, 1000, 600
path = sorted(glob.glob('/kaggle/input/**/bangla_clean*.csv', recursive=True))[0]
df = pd.read_csv(path).reset_index(drop=True); assert len(df) == 14133
try:
    from normalizer import normalize
except Exception as e:
    print('normalizer not available, using NFKC:', e); normalize = lambda s: unicodedata.normalize('NFKC', s)
def sents(t): return [s.strip() for s in re.split(r'(?<=[।!?\.])\s+', str(t)) if s.strip()]
def snippet(t, lo=50, hi=90):
    out, n = [], 0
    for s in sents(t):
        w = len(s.split())
        if n >= lo and n + w > hi: break
        out.append(s); n += w
        if n >= hi: break
    return ' '.join(out)
H = df[df.label == 0].copy()
H = H.groupby('source_file', group_keys=False).apply(lambda g: g.sample(frac=1, random_state=SEED))  # shuffle within source
H = H.sample(frac=1, random_state=SEED)  # mix sources
H['snip'] = H.text.map(snippet); H['snip_wc'] = H.snip.str.split().str.len()
H = H[(H.snip_wc >= 40) & (H.snip_wc <= 120)]
src = H.iloc[:N_T5 + N_BT + N_GEM].copy()
src['method'] = ['banglat5_para'] * N_T5 + ['backtranslation'] * N_BT + ['gemini_para'] * N_GEM
print('source human snippets:', len(src), src.method.value_counts().to_dict(), '| sources:', src.source_file.value_counts().to_dict())

def seq2seq(name, sentences, bs=32, max_new=128, do_norm=True):
    tok = AutoTokenizer.from_pretrained(name, use_fast=False); mdl = AutoModelForSeq2SeqLM.from_pretrained(name).to(DEV).eval()
    if DEV == 'cuda': mdl = mdl.half()
    out = []
    for i in range(0, len(sentences), bs):
        b = [normalize(s) if do_norm else s for s in sentences[i:i + bs]]
        enc = tok(b, return_tensors='pt', padding=True, truncation=True, max_length=128).to(DEV)
        with torch.no_grad():
            g = mdl.generate(**enc, num_beams=4, max_new_tokens=max_new, no_repeat_ngram_size=3, early_stopping=True)
        out += tok.batch_decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    del mdl; torch.cuda.empty_cache(); return out
def by_sentence(texts, fn):
    S, idx = [], []
    for k, t in enumerate(texts):
        for s in sents(t): S.append(s); idx.append(k)
    R = fn(S); res = [[] for _ in texts]
    for k, r in zip(idx, R): res[k].append(r.strip())
    return [' '.join(r) for r in res]
t0 = time.time(); OUT = {}
try:
    part = src[src.method == 'banglat5_para']
    OUT.update(dict(zip(part.index, by_sentence(list(part.snip), lambda S: seq2seq('csebuetnlp/banglat5_banglaparaphrase', S)))))
    print(f'BanglaT5 paraphrase done {(time.time()-t0)/60:.1f} min', flush=True)
except Exception as e: print('BanglaT5 paraphrase FAILED:', type(e).__name__, str(e)[:300], flush=True)
try:
    part = src[src.method == 'backtranslation']
    en = by_sentence(list(part.snip), lambda S: seq2seq('csebuetnlp/banglat5_nmt_bn_en', S))
    bn = by_sentence(en, lambda S: seq2seq('csebuetnlp/banglat5_nmt_en_bn', S, do_norm=False))
    OUT.update(dict(zip(part.index, bn)))
    print(f'back-translation done {(time.time()-t0)/60:.1f} min | example EN: {en[0][:150]}', flush=True)
except Exception as e: print('back-translation FAILED:', type(e).__name__, str(e)[:300], flush=True)

# ---- Gemini paraphrase (key from Kaggle Secrets) ----
from kaggle_secrets import UserSecretsClient
API_KEY = UserSecretsClient().get_secret('GEMINI_API_KEY'); MODEL = 'gemini-3.8-flash'; PRICE_IN, PRICE_OUT, BUDGET = 0.75, 3.75, 2.0
URL = f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent'
lock = threading.Lock(); TOK = [0, 0]; STOP = [False]
def cost(): return TOK[0] / 1e6 * PRICE_IN + TOK[1] / 1e6 * PRICE_OUT
SYS = 'Return only the rewritten Bangla text as plain text. Exactly one version. No explanations, no English, no headings, no markdown, no quotation marks, no notes.'
PROMPT = 'নিচের লেখাটি নিজের ভাষায় নতুন করে লিখুন। অর্থ একই রাখুন এবং দৈর্ঘ্য প্রায় সমান রাখুন। শুধু নতুন লেখাটি দিন:\n\n{text}'
def gemini(text):
    body = {'systemInstruction': {'parts': [{'text': SYS}]}, 'contents': [{'parts': [{'text': PROMPT.format(text=text)}]}],
            'generationConfig': {'temperature': 0.7, 'maxOutputTokens': 4096, 'thinkingConfig': {'thinkingLevel': 'low'}}}
    wait = 5
    for _ in range(8):
        if STOP[0]: return ''
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), method='POST', headers={'x-goog-api-key': API_KEY, 'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=120) as r: d = json.loads(r.read().decode())
            u = d.get('usageMetadata', {})
            with lock:
                TOK[0] += u.get('promptTokenCount', 0); TOK[1] += u.get('candidatesTokenCount', 0) + u.get('thoughtsTokenCount', 0)
                if cost() > BUDGET: STOP[0] = True; print('budget reached')
            parts = d.get('candidates', [{}])[0].get('content', {}).get('parts', [])
            return ''.join(p.get('text', '') for p in parts if not p.get('thought')).strip()
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404): print('fatal', e.code, e.read().decode()[:200]); STOP[0] = True; return ''
        except Exception: pass
        time.sleep(wait); wait = min(wait * 2, 120)
    return ''
part = src[src.method == 'gemini_para']
with ThreadPoolExecutor(6) as ex: OUT.update(dict(zip(part.index, ex.map(gemini, part.snip))))
print(f'Gemini paraphrase done {(time.time()-t0)/60:.1f} min, cost ${cost():.2f}', flush=True)

# ---- quality filter + save ----
def bn_frac(s): s = re.sub(r'\s', '', s); return len(re.findall(r'[ঀ-৿]', s)) / max(1, len(s))
rows = []
for i, r in src.iterrows():
    p = re.sub(r'\s+', ' ', OUT.get(i, '') or '').strip(); wc = len(p.split())
    ok = (bn_frac(p) >= 0.7 and 0.5 <= wc / max(1, r.snip_wc) <= 1.8 and Levenshtein.normalized_distance(r.snip, p) >= 0.15)
    rows.append(dict(src_row=i, method=r.method, ok=ok, human_snippet=r.snip, paraphrase=p, wc_h=r.snip_wc, wc_p=wc,
                     dist=Levenshtein.normalized_distance(r.snip, p) if p else np.nan))
A = pd.DataFrame(rows); A.to_csv('/kaggle/working/hardcase_pairs_all.csv', index=False)
print(A.groupby('method').agg(n=('ok', 'size'), kept=('ok', 'sum'), dist=('dist', 'mean'), wc_h=('wc_h', 'mean'), wc_p=('wc_p', 'mean')).round(3).to_string())
for m in A.method.unique():
    e = A[(A.method == m) & A.ok].head(1)
    if len(e): print(f'\n[{m}] HUMAN: {e.human_snippet.iloc[0][:200]}\n[{m}] PARA : {e.paraphrase.iloc[0][:200]}')
