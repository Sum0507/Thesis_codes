# merge the parallel jobs, print the v4 tables in the same layout as Track A, and add the Track A baselines if present
import glob, pandas as pd, numpy as np
pd.set_option('display.width', 250)
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('/kaggle/working/results_v4_proposed_*.csv'))], ignore_index=True)
R.to_csv('/kaggle/working/results_v4_proposed_ALL.csv', index=False)
P = {}
for f in sorted(glob.glob('/kaggle/working/pred_v4_proposed_*.pkl')): P.update(pd.read_pickle(f))
pd.to_pickle(P, '/kaggle/working/pred_v4_proposed_ALL.pkl')
t = R[R.split == 'test']
ps = t.groupby(['model', 'seed'])[['acc', 'macro_f1', 'roc_auc', 'tpr_at_5fpr_oracle', 'fpr', 'ai_rec', 'test_fpr_at_val_thr', 'test_tpr_at_val_thr']].mean()
print('MAIN TEST, mean over 5 folds then over seeds:'); print(ps.groupby('model').agg(['mean', 'std']).round(3).to_string())
print('\nmacro-F1 per fold (mean over seeds):'); print(t.groupby(['model', 'fold']).macro_f1.mean().unstack().round(3).to_string())
p = R[(R.split == 'paraphrase') & (R.fold == 'ChatGPT')]
print('\nPARAPHRASE SET, models of the ChatGPT fold (mean +/- sd over seeds):')
print(p.groupby('model')[['macro_f1', 'roc_auc', 'ai_rec', 'fpr']].agg(['mean', 'std']).round(3).to_string())
pa = R[R.split == 'paraphrase']
print('\nPARAPHRASE SET, mean over all 5 fold models:'); print(pa.groupby('model')[['macro_f1', 'roc_auc', 'ai_rec', 'fpr']].mean().round(3).to_string())
import glob as g
meta = g.glob('/kaggle/working/bangla_clean_v4.csv') + g.glob('/kaggle/input/**/bangla_clean_v4.csv', recursive=True)
if meta:
    ALL = pd.read_csv(meta[0]); rows = []
    for (fold, model, cond, seed, split), d in P.items():
        if split != 'paraphrase' or fold != 'ChatGPT': continue
        a = d.join(ALL[['pair_sim']]); a = a[a.y == 1]
        for b, gg in a.groupby(pd.cut(a.pair_sim, [0, .5, .7, .8, .9, 1.01]), observed=True): rows.append((model, seed, str(b), len(gg), (gg.prob >= .5).mean()))
    B = pd.DataFrame(rows, columns=['model', 'seed', 'pair_sim', 'n', 'ai_recall'])
    print('\nAI recall on paraphrases by similarity to the human original (ChatGPT fold, mean over seeds):')
    print(B.pivot_table(index='model', columns='pair_sim', values='ai_recall').round(3).to_string())
    B.to_csv('/kaggle/working/analysis_para_bins_proposed.csv', index=False)
print('\ntraining seconds per run:'); print(t.groupby('model').train_secs.mean().round(0).to_string())
