# Merge the parallel jobs and print the Track B v4 tables on the SAME basis as the official Track A table4
# (paraphrase set: mean over all 5 fold models and all seeds), plus the ChatGPT-held-out fold and per-fold views.
import glob, os, zipfile, pandas as pd, numpy as np
OUT = os.environ.get('OUT', '/kaggle/working'); IN = os.environ.get('IN', '/kaggle/input')
pd.set_option('display.width', 250)
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{OUT}/results_v4_proposed_*.csv')) if not f.endswith('_ALL.csv')], ignore_index=True)
R = R.drop_duplicates(subset=['fold', 'model', 'seed', 'split'], keep='last')
R.to_csv(f'{OUT}/results_v4_proposed_ALL.csv', index=False); R.to_csv(f'{OUT}/trackb_results_v4.csv', index=False)
P = {}
for f in sorted(glob.glob(f'{OUT}/pred_v4_proposed_*.pkl')):
    if not f.endswith('_ALL.pkl'): P.update(pd.read_pickle(f))
pd.to_pickle(P, f'{OUT}/pred_v4_proposed_ALL.pkl')
lines = []
def show(title, frame):
    s = f'\n{title}\n{frame.to_string()}'; print(s); lines.append(s)
show('RUNS PER MODEL (fold x seed, test split):', R[R.split == 'test'].groupby('model').size().to_frame('runs'))
t = R[R.split == 'test']
show('UNSEEN-AI TEST: mean over 5 folds, then mean / sd over seeds',
     t.groupby(['model', 'seed'])[['macro_f1', 'roc_auc', 'fpr', 'ai_rec']].mean().groupby('model').agg(['mean', 'std']).round(3))
show('UNSEEN-AI TEST macro-F1 per fold (mean over seeds)', t.groupby(['model', 'fold']).macro_f1.mean().unstack().round(3))
p = R[R.split == 'paraphrase']
show('PARAPHRASE SET, ALL 5 FOLDS (same basis as Track A table4: BanglaBERT full = 0.659)',
     p.groupby('model')[['macro_f1', 'roc_auc', 'ai_rec', 'fpr']].mean().sort_values('macro_f1', ascending=False).round(3))
show('PARAPHRASE SET, seed spread of the all-fold mean (mean / sd over seeds)',
     p.groupby(['model', 'seed']).macro_f1.mean().groupby('model').agg(['mean', 'std']).round(3))
show('PARAPHRASE SET macro-F1 per fold (mean over seeds)', p.groupby(['model', 'fold']).macro_f1.mean().unstack().round(3))
show('PARAPHRASE SET, ChatGPT-held-out fold only (Track A BanglaBERT full = 0.635 on this slice)',
     p[p.fold == 'ChatGPT'].groupby('model')[['macro_f1', 'roc_auc', 'ai_rec', 'fpr']].mean().round(3))
meta = glob.glob(f'{IN}/**/bangla_clean_v4.csv', recursive=True)
if meta:
    ALL = pd.read_csv(meta[0]); rows = []
    for (fold, model, cond, seed, split), d in P.items():
        if split != 'paraphrase': continue
        a = d.join(ALL[['pair_sim']]); a = a[a.y == 1]
        for b, gg in a.groupby(pd.cut(a.pair_sim, [0, .5, .7, .8, .9, 1.01]), observed=True):
            rows.append((fold, model, seed, str(b), len(gg), (gg.prob >= .5).mean()))
    B = pd.DataFrame(rows, columns=['fold', 'model', 'seed', 'pair_sim', 'n', 'ai_recall'])
    B.to_csv(f'{OUT}/analysis_para_bins_proposed.csv', index=False)
    show('AI caught on paraphrases by similarity to the human original (all folds, mean)',
         B.pivot_table(index='model', columns='pair_sim', values='ai_recall').round(3))
open(f'{OUT}/trackb_v4_summary.txt', 'w').write('\n'.join(lines))
with zipfile.ZipFile(f'{OUT}/trackb_v4_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ['results_v4_proposed_ALL.csv', 'pred_v4_proposed_ALL.pkl', 'analysis_para_bins_proposed.csv', 'trackb_v4_summary.txt',
              'trackb_results_v4.csv'] + [os.path.basename(x) for x in glob.glob(f'{OUT}/*.log')]:
        if os.path.exists(f'{OUT}/{f}'): z.write(f'{OUT}/{f}', f)
print('\nWrote trackb_v4_results.zip  <-- download this one file and send it to Claude')
