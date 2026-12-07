# Cross-rewriter analysis. Usage: pip install openpyxl regex rapidfuzz scipy scikit-learn pandas
#   python analyse_round2.py CrossRewriter_ALL_IN_ONE.xlsx round1_texts.csv
import sys, re, regex, openpyxl, pandas as pd, numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
wb = openpyxl.load_workbook(sys.argv[1])
P = re.compile(r'\**\[?\s*(T\d{3})\s*\]?\**[:.\-–]?\s*')
def parse(t):
    out = {}; parts = P.split(str(t or ''))
    for i in range(1, len(parts), 2): out[parts[i]] = parts[i + 1].strip().strip('*').strip()
    return out
X = pd.read_csv(sys.argv[2]).set_index('ID').text.to_dict()
Y = {'gem': {}, 'ds': {}}
for r in wb['1_Round1'].iter_rows(min_row=2, values_only=True):
    if r[0] is None: continue
    Y['gem'].update(parse(r[3])); Y['ds'].update(parse(r[4]))
Z = {}
for r in wb['2_Round2'].iter_rows(min_row=2, values_only=True):
    if r[0] is None: continue
    n = int(r[0]); src = ['X', 'gem', 'ds'][((n - 1) // 10) % 3]
    Z.setdefault((src, 'gem'), {}).update(parse(r[3])); Z.setdefault((src, 'ds'), {}).update(parse(r[4]))
G = lambda s: regex.findall(r'\X', s)                       # grapheme clusters
def d(a, b): a, b = G(a), G(b); return Levenshtein.distance(a, b) / max(len(a), len(b), 1)
rows = []
for t in X:
    row = {'id': t, 'dsY_copy': d(X[t], Y['ds'][t]) < .15}   # DeepSeek just copied the human text -> drop
    for R in ['gem', 'ds']:
        row[f'{R}:X'] = d(X[t], Z[('X', R)][t])
        for S in ['gem', 'ds']: row[f'{R}:{S}'] = d(Y[S][t], Z[(S, R)][t])
    rows.append(row)
D = pd.DataFrame(rows).set_index('id'); D.to_csv('round2_distances.csv')
D = D[~D.dsY_copy]; print('topics used:', len(D)); print((100 * D.drop(columns='dsY_copy').mean()).round(1).to_string())
for R, own, oth in [('gem', 'gem', 'ds'), ('ds', 'ds', 'gem')]:
    a, b, h = D[f'{R}:{own}'], D[f'{R}:{oth}'], D[f'{R}:X']
    print(f'rewriter {R}: own<other p={wilcoxon(a, b).pvalue:.3f} | own<human p={wilcoxon(a, h).pvalue:.3f} | other<human p={wilcoxon(b, h).pvalue:.3f}')
    for S in [own, oth]:
        print(f'   AUC human vs {S} text: {roc_auc_score([1]*len(D)+[0]*len(D), list(-D[f"{R}:{S}"])+list(-h)):.3f}')
