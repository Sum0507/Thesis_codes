# BanglaRAiDAR -- EXTERNAL / CROSS-SOURCE TEST + Binoculars + timing
# Main set : Kaggle dataset bangla-paired-1000 (paired_1000_merge_v2.csv), ChatGPT paraphrases (label 1 = AI)
# External : 1000 texts embedded below (500 human: Ittefaq/Wikipedia; 500 AI from 12 generators), never used for training
# Key from Kaggle Secrets (GEMINI_API_KEY). Settings: GPU T4, Internet ON.
import glob, json, os, time, threading, unicodedata, urllib.request, urllib.error, io, bz2, base64, gc, math, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, regex, torch
from rapidfuzz.distance import Levenshtein
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
warnings.filterwarnings("ignore")
T0 = time.time()
EXT = pd.read_csv(io.BytesIO(bz2.decompress(base64.b64decode(DATA))))
src = glob.glob("/kaggle/input/**/paired_1000_merge_v2.csv", recursive=True)
assert src, "Add the dataset bangla-paired-1000 as input"
MAIN = pd.read_csv(src[0]).reset_index(drop=True)
print("main:", MAIN.shape, "| external:", EXT.shape, EXT.label.value_counts().to_dict(), flush=True)
DEV = "cuda"
SUM = {"timing": {}}
def tm(k, v): SUM["timing"][k] = round(v, 4); print(f"  [time] {k} = {v:.3f}", flush=True)

def auc_report(name, y, s, extra=None):
    a = roc_auc_score(y, s); rec = {"AUC": round(a, 4)}
    if extra: rec.update(extra)
    SUM[name] = rec; print(f"{name:45s} AUC={a:.3f} {extra or ''}", flush=True); return a

def per_gen(name, score, thr=None):
    """AUC of each AI generator vs ALL human texts (higher score = more AI-like)"""
    out = {}; h = score[EXT.label.values == 0]
    for g in sorted(EXT.generator[EXT.label == 1].unique()):
        a = score[(EXT.generator == g).values]
        out[g] = round(roc_auc_score(np.r_[np.zeros(len(h)), np.ones(len(a))], np.r_[h, a]), 3)
    for g in ["ittefaq", "wiki"]:
        hh = score[(EXT.generator == g).values]; aa = score[EXT.label.values == 1]
        out["human:" + g] = round(roc_auc_score(np.r_[np.zeros(len(hh)), np.ones(len(aa))], np.r_[hh, aa]), 3)
    SUM[name + " per-generator"] = out; print("   per generator:", out, flush=True)

# =============== (1) Gemini rewriting on the EXTERNAL set =================
from kaggle_secrets import UserSecretsClient
API_KEY = UserSecretsClient().get_secret("GEMINI_API_KEY")
MODEL = "gemini-3.8-flash"
PRICE_IN, PRICE_OUT = 0.75, 3.75
BUDGET_USD = 1.5
PROMPT = "এই লেখায় কোনো ভুল থাকলে ঠিক করে দিন, শুধু সংশোধিত লেখাটি দিন:\n\n{text}"
SYSTEM = ("Return only the rewritten Bangla text as plain text. Exactly one version. "
          "No explanations, no English, no headings, no markdown, no quotation marks, no notes.")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
def norm(s):
    s = unicodedata.normalize("NFC", str(s))
    for z in "​‌‍﻿": s = s.replace(z, "")
    return " ".join(s.split())
def gd(a, b): return Levenshtein.normalized_distance(regex.findall(r"\X", norm(a)), regex.findall(r"\X", norm(b)))
lock = threading.Lock(); TOK = [0, 0]; LAT = []; THINK = [None]; STOP = [False]
def cost(): return TOK[0] / 1e6 * PRICE_IN + TOK[1] / 1e6 * PRICE_OUT
def call(prompt, think):
    gc_ = {"temperature": 0, "maxOutputTokens": 4096}
    if think is not None: gc_["thinkingConfig"] = think
    body = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": [{"parts": [{"text": prompt}]}], "generationConfig": gc_}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"x-goog-api-key": API_KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r: return json.loads(r.read().decode())
for cand in [{"thinkingLevel": "minimal"}, {"thinkingLevel": "low"}, {"thinkingBudget": 0}, None]:
    try: call(PROMPT.format(text=EXT.text.iloc[0]), cand); THINK[0] = cand; print("thinking:", cand); break
    except urllib.error.HTTPError as e: print("not accepted:", cand, e.code)
def gemini(prompt):
    wait = 5
    for _ in range(8):
        if STOP[0]: return ""
        try:
            t = time.time(); d = call(prompt, THINK[0]); lat = time.time() - t
            u = d.get("usageMetadata", {}); parts = d.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            with lock:
                LAT.append(lat); TOK[0] += u.get("promptTokenCount", 0)
                TOK[1] += u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
                if cost() > BUDGET_USD and not STOP[0]: STOP[0] = True; print("!!! budget reached, stopping")
            return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404): print("fatal", e.code, e.read().decode()[:200]); STOP[0] = True; return ""
            print("  error", e.code, "retry", wait)
        except Exception as e: print("  network", type(e).__name__, "retry", wait)
        time.sleep(wait); wait = min(wait * 2, 120)
    return ""
t = time.time()
with ThreadPoolExecutor(4) as ex: RW = list(ex.map(lambda s: gemini(PROMPT.format(text=s)), EXT.text))
wall = time.time() - t
EXT["rewrite"] = RW; EXT["d_gemini"] = [gd(a, b) if b else np.nan for a, b in zip(EXT.text, RW)]
EXT.to_csv("/kaggle/working/external_gemini_rewrites.csv", index=False)
print(f"Gemini: {len(RW)} texts, {EXT.d_gemini.isna().sum()} failed, cost ${cost():.3f}, wall {wall/60:.1f} min", flush=True)
tm("gemini_latency_s_per_text_mean", float(np.mean(LAT))); tm("gemini_wall_min_1000_texts_4threads", wall / 60)
SUM["gemini_cost_usd_external_1000"] = round(cost(), 4)
ok = EXT.d_gemini.notna().values
SUM["gemini_mean_d"] = {g: round(float(v), 4) for g, v in EXT[ok].groupby("generator").d_gemini.mean().items()}
SUM["gemini_mean_d_by_label"] = {int(k): round(float(v), 4) for k, v in EXT[ok].groupby("label").d_gemini.mean().items()}
dfill = EXT.d_gemini.fillna(EXT.d_gemini.median()).values
auc_report("EXT rewriting Gemini (d, AI-edited-more sign from main set)", EXT.label.values, dfill,
           {"mean_d_human": SUM["gemini_mean_d_by_label"].get(0), "mean_d_AI": SUM["gemini_mean_d_by_label"].get(1)})
per_gen("EXT rewriting Gemini", dfill)
print(f"[{(time.time()-T0)/60:.0f} min]", flush=True)

# =============== (2) Supervised: train on MAIN (ChatGPT paraphrases), test on EXTERNAL =================
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
def sup_report(name, p, t_train, t_inf):
    y = EXT.label.values
    auc_report("EXT supervised " + name, y, p, {"acc": round(accuracy_score(y, p > .5), 4), "macroF1": round(f1_score(y, p > .5, average="macro"), 4),
               "human_flagged_AI_%": round(100 * float((p[y == 0] > .5).mean()), 1), "AI_detected_%": round(100 * float((p[y == 1] > .5).mean()), 1)})
    det = {g: round(100 * float((p[(EXT.generator == g).values] > .5).mean()), 1) for g in EXT.generator.unique()}
    SUM["EXT supervised " + name + " %predicted-AI by source"] = det; print("   % predicted AI:", det, flush=True)
    tm(name + " train_s (2000 texts)", t_train); tm(name + " infer_ms_per_text", 1000 * t_inf / len(EXT))
for an, ng, nm in [("word", (1, 2), "TF-IDF word+LR"), ("char_wb", (2, 5), "TF-IDF char+LR")]:
    t = time.time(); v = TfidfVectorizer(analyzer=an, ngram_range=ng, min_df=2, sublinear_tf=True, max_features=200000)
    m = LogisticRegression(max_iter=3000, C=4).fit(v.fit_transform(MAIN.text), MAIN.label); tt = time.time() - t
    t = time.time(); p = m.predict_proba(v.transform(EXT.text))[:, 1]; ti = time.time() - t
    sup_report(nm, p, tt, ti); EXT["p_" + nm] = p
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup, AutoModelForCausalLM
def finetune_predict(mid, epochs=3, lr=2e-5, bs=16, max_len=256):
    torch.manual_seed(42); tok = AutoTokenizer.from_pretrained(mid)
    mdl = AutoModelForSequenceClassification.from_pretrained(mid, num_labels=2).to(DEV)
    X = tok(list(MAIN.text), truncation=True, max_length=max_len, padding=True, return_tensors="pt"); y = torch.tensor(MAIN.label.values)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01); steps = epochs * math.ceil(len(y) / bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.cuda.amp.GradScaler()
    t = time.time(); mdl.train()
    for ep in range(epochs):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), bs):
            b = perm[i:i + bs]
            with torch.autocast("cuda", dtype=torch.float16):
                out = mdl(input_ids=X["input_ids"][b].to(DEV), attention_mask=X["attention_mask"][b].to(DEV), labels=y[b].to(DEV))
            opt.zero_grad(); scaler.scale(out.loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    torch.cuda.synchronize(); tt = time.time() - t
    mdl.eval(); Xe = tok(list(EXT.text), truncation=True, max_length=max_len, padding=True, return_tensors="pt"); ps = []
    t = time.time()
    with torch.no_grad():
        for i in range(0, len(EXT), 64):
            with torch.autocast("cuda", dtype=torch.float16):
                lg = mdl(input_ids=Xe["input_ids"][i:i + 64].to(DEV), attention_mask=Xe["attention_mask"][i:i + 64].to(DEV)).logits
            ps.append(torch.softmax(lg.float(), -1)[:, 1].cpu())
    torch.cuda.synchronize(); ti = time.time() - t
    del mdl, opt; gc.collect(); torch.cuda.empty_cache()
    return torch.cat(ps).numpy(), tt, ti
for mid, nm in [("csebuetnlp/banglabert", "BanglaBERT"), ("xlm-roberta-base", "XLM-R base")]:
    try:
        p, tt, ti = finetune_predict(mid); sup_report(nm, p, tt, ti); EXT["p_" + nm] = p
    except Exception as e: print(nm, "FAILED", type(e).__name__, str(e)[:200]); gc.collect(); torch.cuda.empty_cache()
print(f"[{(time.time()-T0)/60:.0f} min]", flush=True)

# =============== (3) Zero-shot with BLOOM-1.7B on BOTH sets, incl. Binoculars (small batches -> no OOM) =================
def load_lm(mid):
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok, AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16).to(DEV).eval()
@torch.no_grad()
def stats(texts, tok, m_perf, m_obs=None, bs=2, max_len=256):
    out = {k: [] for k in ["loglik", "logrank", "entropy", "fastdetect", "binoculars"]}
    for i in range(0, len(texts), bs):
        t = tok(list(texts[i:i + bs]), return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(DEV)
        ids, am = t["input_ids"], t["attention_mask"]
        lp_s = torch.log_softmax(m_perf(input_ids=ids, attention_mask=am).logits[:, :-1].float(), -1)
        lp_r = torch.log_softmax(m_obs(input_ids=ids, attention_mask=am).logits[:, :-1].float(), -1) if m_obs is not None else lp_s
        lab = ids[:, 1:]; msk = am[:, 1:].float(); n = msk.sum(-1).clamp(min=1); p_r = lp_r.exp()
        ll = lp_s.gather(-1, lab[..., None]).squeeze(-1); rank = (lp_s > ll[..., None]).sum(-1).float() + 1
        ent = -(lp_s.exp() * lp_s).sum(-1); mu = (p_r * lp_s).sum(-1); var = (p_r * lp_s.pow(2)).sum(-1) - mu.pow(2)
        out["loglik"] += ((ll * msk).sum(-1) / n).tolist(); out["logrank"] += ((torch.log(rank) * msk).sum(-1) / n).tolist()
        out["entropy"] += ((ent * msk).sum(-1) / n).tolist()
        out["fastdetect"] += (((ll - mu) * msk).sum(-1) / ((var * msk).sum(-1).sqrt() + 1e-6)).tolist()
        xent = -(p_r * lp_s).sum(-1); out["binoculars"] += ((-(ll * msk).sum(-1) / n) / ((xent * msk).sum(-1) / n)).tolist()
        del lp_s, lp_r, p_r
    return {k: np.array(v) for k, v in out.items()}
try:
    tok, mb = load_lm("bigscience/bloom-1b7")
    for setname, D in [("MAIN", MAIN), ("EXT", EXT)]:
        t = time.time(); s = stats(D.text.values, tok, mb); torch.cuda.synchronize()
        if setname == "EXT": tm("BLOOM-1.7B scoring ms_per_text", 1000 * (time.time() - t) / len(D))
        y = D.label.values
        for k, sign in [("loglik", 1), ("logrank", -1), ("entropy", -1), ("fastdetect", 1)]:
            a = auc_report(f"{setname} zero-shot {k} [BLOOM-1.7B]", y, sign * s[k]); SUM[f"{setname} zero-shot {k} [BLOOM-1.7B]"]["oracle"] = round(max(a, 1 - a), 4)
            if setname == "EXT": per_gen(f"EXT zero-shot {k}", sign * s[k])
        if setname == "MAIN":
            w = pd.DataFrame({"p": D.pair_id, "l": y, "s": s["loglik"]}).pivot(index="p", columns="l", values="s")
            SUM["MAIN human-more-probable-%"] = round(100 * float((w[0] > w[1]).mean()), 1)
    _, mi = load_lm("bigscience/bloomz-1b7")
    for setname, D in [("MAIN", MAIN), ("EXT", EXT)]:
        t = time.time(); s2 = stats(D.text.values, tok, mi, mb); torch.cuda.synchronize()
        if setname == "EXT": tm("Binoculars (2x1.7B) ms_per_text", 1000 * (time.time() - t) / len(D))
        a = auc_report(f"{setname} zero-shot Binoculars [BLOOMZ/BLOOM-1.7B]", D.label.values, -s2["binoculars"])
        SUM[f"{setname} zero-shot Binoculars [BLOOMZ/BLOOM-1.7B]"]["oracle"] = round(max(a, 1 - a), 4)
        if setname == "EXT": per_gen("EXT zero-shot Binoculars", -s2["binoculars"])
    del mb, mi; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    print("ZERO-SHOT FAILED", type(e).__name__, str(e)[:300])
EXT.drop(columns=["rewrite"]).to_csv("/kaggle/working/external_scores.csv", index=False)
json.dump(SUM, open("/kaggle/working/external_summary.json", "w"), ensure_ascii=False, indent=1)
print("\n=== SUMMARY JSON ===\n" + json.dumps(SUM, ensure_ascii=False))
print(f"\nDone in {(time.time()-T0)/60:.0f} min")
