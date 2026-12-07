# Cross-rewriter analysis, 3 AIs. Usage: python analyse_3ai.py CrossRewriter_3AI_300texts.xlsx all_texts_300.csv
import sys, re, regex, openpyxl, pandas as pd, numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
wb = openpyxl.load_workbook(sys.argv[1]); AI = ['gem', 'ds', 'gpt']; NAME = dict(gem='Gemini', ds='DeepSeek', gpt='ChatGPT')
P = re.compile(r'\**\[?\s*(T\d{3})\s*\]?\**[:.\-–]?\s*')
def parse(t):
    out = {}; parts = P.split(str(t or ''))
    for i in range(1, len(parts), 2): out[parts[i]] = parts[i + 1].strip().strip('*').strip()
    return out
X = pd.read_csv(sys.argv[2]).set_index('ID').text.to_dict()
Y = {a: {} for a in AI}
for r in wb['1_Round1'].iter_rows(min_row=2, values_only=True):
    if r[0] is None: continue
    for j, a in enumerate(AI): Y[a].update(parse(r[3 + j]))
Z = {}
for r in wb['2_Round2'].iter_rows(min_row=2, values_only=True):
    if r[0] is None: continue
    src = ['X', 'gem', 'ds', 'gpt'][(int(r[0]) - 1) // 30]
    for j, a in enumerate(AI): Z.setdefault((src, a), {}).update(parse(r[3 + j]))
G = lambda s: regex.findall(r'\X', s)
def d(a, b): a, b = G(a), G(b); return Levenshtein.distance(a, b) / max(len(a), len(b), 1)
rows = []
for t in X:
    row = {'id': t}
    for S in AI: row[f'copy_{S}'] = d(X[t], Y[S][t]) < .15 if t in Y[S] else np.nan   # paraphraser just copied -> drop
    for R in AI:
        row[f'{R}:X'] = d(X[t], Z[('X', R)][t]) if t in Z.get(('X', R), {}) else np.nan
        for S in AI:
            y, z = Y[S].get(t), Z.get((S, R), {}).get(t)
            row[f'{R}:{S}'] = d(y, z) if y and z else np.nan
    rows.append(row)
D = pd.DataFrame(rows).set_index('id'); D.to_csv('distances_3ai.csv')
print('paraphraser copies (dropped per paraphraser):', {S: int((D[f'copy_{S}'] == True).sum()) for S in AI})
print('\n% of letters changed (rows = rewriter, cols = text), n = usable topics')
tab = {}
for R in AI:
    tab[NAME[R]] = {'human': 100 * D[f'{R}:X'].mean()}
    for S in AI: tab[NAME[R]][NAME[S] + ' text'] = 100 * D.loc[D[f'copy_{S}'] != True, f'{R}:{S}'].mean()
print(pd.DataFrame(tab).T.round(2).to_string())
print('\nself-recognition: own text vs each other AI text (same topics, Wilcoxon), and AUC human vs text')
for R in AI:
    for S in AI:
        if S == R: continue
        m = (D[f'copy_{R}'] != True) & (D[f'copy_{S}'] != True) & D[f'{R}:{R}'].notna() & D[f'{R}:{S}'].notna()
        if m.sum() < 10: continue
        a, b = D.loc[m, f'{R}:{R}'], D.loc[m, f'{R}:{S}']
        print(f'{NAME[R]:8s} own {100*a.mean():.2f}% vs {NAME[S]} text {100*b.mean():.2f}%  n={m.sum()}  p={wilcoxon(a, b).pvalue:.4f}')
    for S in AI:
        m = (D[f'copy_{S}'] != True) & D[f'{R}:{S}'].notna() & D[f'{R}:X'].notna()
        if m.sum() < 10: continue
        print(f'   AUC human vs {NAME[S]} text (rewriter {NAME[R]}): {roc_auc_score([1]*m.sum()+[0]*m.sum(), list(-D.loc[m, f"{R}:{S}"])+list(-D.loc[m, f"{R}:X"])):.3f}')
