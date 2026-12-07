# BanglaRAiDAR -- CONTROLLED TEST: paraphrased vs freely written AI text on the SAME topics
# For 250 human texts (from bangla-paired-1000, held out from training):
#   C0 human text | C1 old ChatGPT paraphrase (from dataset) | C2 Gemini paraphrase | C3 Gemini free writing from a headline only
# Tests: Gemini "fix" rewriting edit distance, BLOOM-1.7B log-likelihood / Fast-DetectGPT, Binoculars, BanglaBERT trained on the other 750 pairs.
# Key from Kaggle Secrets (GEMINI_API_KEY). Settings: GPU T4, Internet ON.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rapidfuzz", "regex"], check=False)
import glob, json, time, threading, unicodedata, urllib.request, urllib.error, gc, math, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, regex, torch
from rapidfuzz.distance import Levenshtein
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon
warnings.filterwarnings("ignore")
T0 = time.time(); DEV = "cuda"; N = 250
src = glob.glob("/kaggle/input/**/paired_1000_merge_v2.csv", recursive=True); assert src
P = pd.read_csv(src[0])
ids = np.random.RandomState(7).permutation(sorted(P.pair_id.unique()))
test_ids, train_ids = set(ids[:N]), set(ids[N:])
H = P[(P.label == 0) & P.pair_id.isin(test_ids)].sort_values("pair_id").reset_index(drop=True)
C = P[(P.label == 1) & P.pair_id.isin(test_ids)].set_index("pair_id").loc[H.pair_id].reset_index()
TR = P[P.pair_id.isin(train_ids)].reset_index(drop=True)
print("test pairs:", len(H), "| train texts:", len(TR), flush=True)

from kaggle_secrets import UserSecretsClient
API_KEY = UserSecretsClient().get_secret("GEMINI_API_KEY")
MODEL = "gemini-3.8-flash"; PRICE_IN, PRICE_OUT = 0.75, 3.75; BUDGET_USD = 2.0
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
SYS = "Return only Bangla plain text. No explanations, no English, no headings, no markdown, no quotation marks."
P_FIX = "এই লেখায় কোনো ভুল থাকলে ঠিক করে দিন, শুধু সংশোধিত লেখাটি দিন:\n\n{text}"
P_PARA = ("Paraphrase the following Bangla news text in Bangla. Keep the meaning but change the wording and sentence structure. "
          "Keep about the same length. Return only the paraphrased Bangla text.\n\n{text}")
P_HEAD = "Write a short Bangla headline (at most 10 words) that states only the topic of this text. Return only the headline.\n\n{text}"
P_FREE = ("Write a short original Bangla news paragraph of about 300 characters on this topic: {head}\n"
          "Write it yourself from scratch. Return only the Bangla paragraph.")
def norm(s):
    s = unicodedata.normalize("NFC", str(s))
    for z in "​‌‍﻿": s = s.replace(z, "")
    return " ".join(s.split())
def trunc(s, n=350):
    s = norm(s)
    if len(s) <= n: return s
    c = s[:n]; i = c.rfind(" ")
    return c[:i] if i > 200 else c
def gd(a, b): return Levenshtein.normalized_distance(regex.findall(r"\X", norm(a)), regex.findall(r"\X", norm(b)))
lock = threading.Lock(); TOK = [0, 0]; STOP = [False]; THINK = [None]
def cost(): return TOK[0] / 1e6 * PRICE_IN + TOK[1] / 1e6 * PRICE_OUT
def call(prompt, think, temp):
    g = {"temperature": temp, "maxOutputTokens": 4096}
    if think is not None: g["thinkingConfig"] = think
    body = {"systemInstruction": {"parts": [{"text": SYS}]}, "contents": [{"parts": [{"text": prompt}]}], "generationConfig": g}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"x-goog-api-key": API_KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r: return json.loads(r.read().decode())
for cand in [{"thinkingLevel": "low"}, {"thinkingBudget": 0}, None]:
    try: call("হ্যালো", cand, 0); THINK[0] = cand; print("thinking:", cand); break
    except urllib.error.HTTPError as e: print("not accepted:", cand, e.code)
def gemini(prompt, temp=0.0):
    wait = 5
    for _ in range(8):
        if STOP[0]: return ""
        try:
            d = call(prompt, THINK[0], temp); u = d.get("usageMetadata", {})
            parts = d.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            with lock:
                TOK[0] += u.get("promptTokenCount", 0); TOK[1] += u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
                if cost() > BUDGET_USD and not STOP[0]: STOP[0] = True; print("!!! budget reached")
            return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404): print("fatal", e.code, e.read().decode()[:200]); STOP[0] = True; return ""
        except Exception: pass
        time.sleep(wait); wait = min(wait * 2, 120)
    return ""
def pmap(f, xs):
    with ThreadPoolExecutor(4) as ex: return list(ex.map(f, xs))
# --- generation (generation uses temperature 0.7, like normal use; rewriting test uses 0) ---
t = time.time()
para = pmap(lambda x: gemini(P_PARA.format(text=x), 0.7), H.text)
head = pmap(lambda x: gemini(P_HEAD.format(text=x), 0.0), H.text)
free = pmap(lambda h: gemini(P_FREE.format(head=h), 0.7) if h else "", head)
print(f"generation done {(time.time()-t)/60:.1f} min, cost so far ${cost():.3f}", flush=True)
D = pd.concat([
    pd.DataFrame({"pair_id": H.pair_id, "cond": "human", "label": 0, "text": H.text.map(trunc)}),
    pd.DataFrame({"pair_id": H.pair_id, "cond": "chatgpt_paraphrase", "label": 1, "text": C.text.map(trunc)}),
    pd.DataFrame({"pair_id": H.pair_id, "cond": "gemini_paraphrase", "label": 1, "text": [trunc(x) for x in para]}),
    pd.DataFrame({"pair_id": H.pair_id, "cond": "gemini_free", "label": 1, "text": [trunc(x) for x in free], "headline": head}),
], ignore_index=True)
D = D[D.text.str.len() >= 50].reset_index(drop=True)
print(D.groupby("cond").text.apply(lambda s: s.str.len().mean()).round(0).to_dict(), D.cond.value_counts().to_dict(), flush=True)
# overlap check: how much of the human text each AI version reuses
hmap = dict(zip(H.pair_id, H.text.map(trunc)))
D["dist_to_human"] = [gd(hmap[p], x) if c != "human" else 0.0 for p, c, x in zip(D.pair_id, D.cond, D.text)]
# --- rewriting test ---
t = time.time()
rw = pmap(lambda x: gemini(P_FIX.format(text=x), 0.0), D.text)
D["rewrite"] = rw; D["d"] = [gd(a, b) if b else np.nan for a, b in zip(D.text, rw)]
print(f"rewriting done {(time.time()-t)/60:.1f} min, total cost ${cost():.3f}", flush=True)
D.to_csv("/kaggle/working/controlled_texts.csv", index=False)
SUM = {"cost_usd": round(cost(), 4), "n_pairs": int(H.shape[0])}
SUM["mean_len"] = D.groupby("cond").text.apply(lambda s: float(s.str.len().mean())).round(1).to_dict()
SUM["mean_dist_to_human"] = D[D.cond != "human"].groupby("cond").dist_to_human.mean().round(4).to_dict()
SUM["mean_d"] = D.groupby("cond").d.mean().round(4).to_dict()
def compare(score_col, name):
    out = {}; h = D[D.cond == "human"].set_index("pair_id")[score_col]
    for c in ["chatgpt_paraphrase", "gemini_paraphrase", "gemini_free"]:
        a = D[D.cond == c].set_index("pair_id")[score_col]
        j = pd.concat([h.rename("h"), a.rename("a")], axis=1).dropna()
        auc = roc_auc_score(np.r_[np.zeros(len(j)), np.ones(len(j))], np.r_[j.h, j.a])
        out[c] = {"AUC_AI": round(float(auc), 4), "AI_higher_%": round(100 * float((j.a > j.h).mean()), 1),
                  "wilcoxon_p": float(wilcoxon(j.h, j.a).pvalue), "n": int(len(j))}
    SUM[name] = out; print(name, json.dumps(out), flush=True)
compare("d", "rewriting_gemini")
# --- zero-shot with BLOOM ---
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
def load_lm(mid):
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok, AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16).to(DEV).eval()
@torch.no_grad()
def stats(texts, tok, m_perf, m_obs=None, bs=2, max_len=256):
    out = {k: [] for k in ["loglik", "fastdetect", "binoculars"]}
    for i in range(0, len(texts), bs):
        t_ = tok(list(texts[i:i + bs]), return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(DEV)
        ids_, am = t_["input_ids"], t_["attention_mask"]
        lp_s = torch.log_softmax(m_perf(input_ids=ids_, attention_mask=am).logits[:, :-1].float(), -1)
        lp_r = torch.log_softmax(m_obs(input_ids=ids_, attention_mask=am).logits[:, :-1].float(), -1) if m_obs is not None else lp_s
        lab = ids_[:, 1:]; msk = am[:, 1:].float(); n = msk.sum(-1).clamp(min=1); p_r = lp_r.exp()
        ll = lp_s.gather(-1, lab[..., None]).squeeze(-1)
        mu = (p_r * lp_s).sum(-1); var = (p_r * lp_s.pow(2)).sum(-1) - mu.pow(2)
        out["loglik"] += ((ll * msk).sum(-1) / n).tolist()
        out["fastdetect"] += (((ll - mu) * msk).sum(-1) / ((var * msk).sum(-1).sqrt() + 1e-6)).tolist()
        xent = -(p_r * lp_s).sum(-1); out["binoculars"] += ((-(ll * msk).sum(-1) / n) / ((xent * msk).sum(-1) / n)).tolist()
        del lp_s, lp_r, p_r
    return {k: np.array(v) for k, v in out.items()}
try:
    tok, mb = load_lm("bigscience/bloom-1b7"); s = stats(D.text.values, tok, mb)
    D["loglik"] = s["loglik"]; D["fastdetect"] = s["fastdetect"]
    compare("loglik", "zeroshot_loglik"); compare("fastdetect", "zeroshot_fastdetect")
    _, mi = load_lm("bigscience/bloomz-1b7"); s2 = stats(D.text.values, tok, mi, mb)
    D["binoculars_neg"] = -s2["binoculars"]; compare("binoculars_neg", "zeroshot_binoculars")
    del mb, mi; gc.collect(); torch.cuda.empty_cache()
except Exception as e: print("ZERO-SHOT FAILED", type(e).__name__, str(e)[:300])
# --- BanglaBERT trained on the other 750 pairs (human vs ChatGPT paraphrase) ---
try:
    torch.manual_seed(42); mid = "csebuetnlp/banglabert"; tok = AutoTokenizer.from_pretrained(mid)
    mdl = AutoModelForSequenceClassification.from_pretrained(mid, num_labels=2).to(DEV)
    X = tok(list(TR.text), truncation=True, max_length=256, padding=True, return_tensors="pt"); y = torch.tensor(TR.label.values)
    opt = torch.optim.AdamW(mdl.parameters(), lr=2e-5, weight_decay=0.01); steps = 3 * math.ceil(len(y) / 16)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.cuda.amp.GradScaler(); mdl.train()
    for ep in range(3):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 16):
            b = perm[i:i + 16]
            with torch.autocast("cuda", dtype=torch.float16):
                o = mdl(input_ids=X["input_ids"][b].to(DEV), attention_mask=X["attention_mask"][b].to(DEV), labels=y[b].to(DEV))
            opt.zero_grad(); scaler.scale(o.loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    mdl.eval(); Xe = tok(list(D.text), truncation=True, max_length=256, padding=True, return_tensors="pt"); ps = []
    with torch.no_grad():
        for i in range(0, len(D), 64):
            with torch.autocast("cuda", dtype=torch.float16):
                lg = mdl(input_ids=Xe["input_ids"][i:i + 64].to(DEV), attention_mask=Xe["attention_mask"][i:i + 64].to(DEV)).logits
            ps.append(torch.softmax(lg.float(), -1)[:, 1].cpu())
    D["banglabert_p"] = torch.cat(ps).numpy(); compare("banglabert_p", "supervised_banglabert")
    SUM["banglabert_flagged_AI_%"] = D.groupby("cond").banglabert_p.apply(lambda p: round(100 * float((p > .5).mean()), 1)).to_dict()
except Exception as e: print("BANGLABERT FAILED", type(e).__name__, str(e)[:300])
D.drop(columns=["rewrite"]).to_csv("/kaggle/working/controlled_scores.csv", index=False)
json.dump(SUM, open("/kaggle/working/controlled_summary.json", "w"), ensure_ascii=False, indent=1)
print("\n=== SUMMARY JSON ===\n" + json.dumps(SUM, ensure_ascii=False))
print("examples:"); [print(c, "|", D[D.cond == c].text.iloc[0][:200]) for c in D.cond.unique()]
print(f"Done in {(time.time()-T0)/60:.0f} min")
