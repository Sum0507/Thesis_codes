# Hard cases fix ranking on paraphrased Bangla

**The one strong claim (no "but"):** Adding paraphrase hard cases and short human hard negatives to training raised both paraphrase macro-F1 and AUC over the plain detector for all 10 model types, in all 60 held-out-generator fold runs, and all 10 gains are statistically significant. **The novelty sentence to pair with it:** To our knowledge, this is the first Bangla study, and the first outside English that we found, to train AI-text detectors on paraphrase hard cases and to measure false alarms on human text before and after that training, across ten detector families from naive Bayes to BanglaBERT. Both sentences hold on the audited files. The problem statement behind them is also solid: all 13 plain detectors score macro-F1 .93 to .99 on unseen AI models but only .41 to .66 on paraphrased text. The weak spots are elsewhere. The recipe brings false alarms below the plain model for only 3 of 10 models. The "caught at 5% false alarm" numbers use a threshold picked on the test set. Several README lines are wrong or mix bases. The data and splits are leak-free and the folds match row for row across all scripts. But the package cannot rerun the significance checks, and most recipe results rest on one seed. Against 2023 to 2026 work, the benchmark and the false-alarm findings are new for Bangla, not new as ideas, so DAMAGE, Pangram and Shill & Nandi must be cited next to the novelty sentence.

## Read this first: words, metrics and bases

A few terms come up again and again. **Macro-F1** is the average of the F1 score for the human class and the F1 score for the AI class, at a 0.5 cut-off. **AUC** (ROC-AUC) measures how well the model ranks AI texts above human texts, with no cut-off; 0.5 is a coin flip and 1.0 is perfect. **False alarm** (FA) is the share of human texts flagged as AI. On the paraphrase set it is measured on its 896 human originals, at the 0.5 cut-off. **Caught at 5% FA** is the share of AI texts caught when the cut-off is moved so that only 5% of humans are flagged.

Every number below carries its basis. These are the tags used:

| Tag | Meaning |
|---|---|
| s42 | seed 42 only |
| 3-seed mean | mean over seeds 42, 43 and 44 |
| 5 folds | mean over the 5 leave-one-generator-out folds (Gemini, ChatGPT, DeepSeek, Grok-4 Fast, Others) |
| one fold | one fold only (named) |
| para set | the paraphrase test set: 1,934 texts, 1,038 ChatGPT paraphrases plus 896 human originals |

"Plain" means the Track A model with no hard cases. "HC" means plain plus paraphrase hard cases. "HN" means HC plus hard negatives, the full recipe. Never put an s42 number and a 3-seed-mean number in the same sentence of the thesis.

## What the thesis really achieved

These are the results that survive the audit, from strongest to weakest:

1. **A leak-free Bangla benchmark that exposes the paraphrase gap.** All 13 plain detectors score macro-F1 .927 (DistilBERT LoRA) to .988 (BanglaBERT LoRA) on unseen-AI test sets, but .410 to .659 on the para set (both 3-seed mean where 3 seeds exist, otherwise s42; 5 folds) ([table2](/mnt/project-files/track-a-v4/results/table2_overall_metrics.csv), [table4](/mnt/project-files/track-a-v4/results/table4_paraphrase.csv)). No model reaches .72 on the para set in any single fold; the best single fold is .710 (BanglaBERT full, Gemini fold, recomputed from [results_v4.csv](/mnt/project-files/track-a-v4/results/results_v4.csv)).
2. **A training recipe that lifts paraphrase ranking for every model.** HC plus HN raises para macro-F1 and AUC on all 10 model types, in 60 of 60 fold runs, all significant (transformers and classical s42, char-CNN 3 seeds; 5 folds) ([paired tests](/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/paired_tests_transformers_vs_trackA.csv)).
3. **A measured false-alarm cost, and a partial fix.** Hard cases alone raise false alarms on 9 of 10 models. Adding hard negatives lowers them again on 10 of 10 models, compared with HC. Only 3 of 10 end below the plain model ([classical comparison](/mnt/project-files/trackb-v4/hardcases-colab/results/comparison_classical.csv)).
4. **A negative result for rewrite-based detection in Bangla.** RAiDAR reaches only AUC .553 (word level, older v3 data, 1,000 texts) ([raidar check](/mnt/project-files/trackb-v4/limitations/raidar_on_v4_check.txt)). A 3-AI cross-rewriter test shows that every AI edits ChatGPT's text least, so edit size tracks the source text, not who wrote it ([distances_3ai.csv](/mnt/project-files/trackb-v4/cross-rewriter/results/distances_3ai.csv)).
5. **Smaller findings.** AI-polished human text is not flagged more than plain human text (AUC .47 to .53). Hard cases did not transfer to the outside Rupa & Roy data (char-CNN only). A 1 MB char-CNN with the recipe (.655, 3-seed mean, 5 folds) lands next to plain BanglaBERT full (.659, s42, 5 folds) ([trackb_results_v4.csv](/mnt/project-files/trackb-v4/trackb_results_v4.csv)).

## Solid, carries a "but", or weak: the claim-by-claim verdict

The table rates every main claim. "Strong" means no "but" is needed. "But" means it holds with a stated caveat. "Weak" means do not make it as a general claim.

| # | Claim | Numbers (basis) | Verdict |
|---|---|---|---|
| 1 | Plain detectors collapse on paraphrase | Normal .927 to .988; para .410 to .659 (3-seed mean where available, 5 folds) | **Strong** |
| 2 | HC plus HN raises para F1 and AUC on all 10 models | BanglaBERT full F1 .659 to .797, AUC .715 to .856; LoRA F1 .411 to .813, AUC .501 to .867; NB F1 .551 to .569 (s42, 5 folds). 60/60 fold runs up | **Strong** |
| 3 | HC alone raises para F1 and AUC on all 10 | BanglaBERT full F1 .659 to .748, AUC .715 to .860 (s42, 5 folds). XLM-R F1 gain only p=.046 | **Strong** |
| 4 | Every AI rewriter edits ChatGPT's text least | 9 of 9 bootstrap contrasts above 0 (topic bootstrap, 3,000 draws) | **Strong**, but only descriptive |
| 5 | HC raises false alarms | Significant on 9 of 10. BanglaBERT full 29% to 43%, MuRIL 24% to 53%, XLM-R 28% to 68% (s42, 5 folds). LoRA +2.6 pts, not significant | **But**: 9/10, not 10/10, and mostly a short-text effect |
| 6 | Adding HN lowers false alarms (vs HC) | All 10 significant. Transformers drop 12.4 to 19.0 pts; RF drops 36.0 pts (s42, 5 folds) | **But**: AI caught also falls on all 10, and it acts mostly like moving the threshold |
| 7 | More paraphrases caught at 5% FA | BanglaBERT full 19.4% to 35.2%, LoRA 1.3% to 26.6% (s42, 5 folds); 8 of 10 significant | **But**: oracle threshold; the full-recipe catch rate stays at or under 35%; for BanglaBERT full, HC alone catches more (39.8%) than HN (35.2%, p=.018) |
| 8 | Normal-test performance is kept | BanglaBERT full F1 .984 to .976, LoRA .987 to .972 (s42, 5 folds) | **But**: small average cost; the Gemini fold drops 2.7 to 6.7 pts for all 5 transformers |
| 9 | RAiDAR fails in Bangla | AUC .553 (v3 data, 1,000 texts); .560 on the 969 texts still in v4; Gemini fold alone .795 | **But**: older data, no confidence interval |
| 10 | Only DeepSeek recognises its own text | Writer-wise ratio: DeepSeek .27 vs .80 and .45 by the other rewriters | **But**: DeepSeek edits ChatGPT's text even less than its own |
| 11 | AI-polished humans are not flagged | Polished vs human AUC .47 to .53, all models (s42) | **But**: plain humans are already flagged 13% to 66%; not an unseen-generator test |
| 12 | Hard cases do not transfer outside | Char-CNN F1 .560 to .539, FA 27.1% to 65.9% (s42) | **But**: char-CNN only; data now withdrawn |
| 13 | HC to HN raises F1 on all 10 models | Transformers +.030 to +.061; RF +.005 (p=.60); NB -.011 (worse) | **Weak** for all 10; "but" for transformers only |
| 14 | Full recipe brings FA below plain | Only BanglaBERT full (29% to 24%), LoRA (31% to 21%) and RF (37% to 19%). XLM-R ends 26.8 pts above plain | **Not supported** in general (3/10) |
| 15 | Recipe beats plain on F1, AUC and FA at once | 3 of 10 models (s42, 5 folds) | **Weak** |
| 16 | BanglaBERT full and LoRA win on F1 and FA with under 1 pt normal-test loss | LoRA loses 1.5 pts; BanglaBERT full holds in only 3 of 5 folds | **Not supported** as stated |
| 17 | Contrastive loss (model D) adds over hard cases (B) | F1 .728 to .734, but AUC drops .033 and caught at 5% FA drops .204 (3-seed mean, 5 folds) | **Not supported** |

Sources: [summary_seed42_all_folds.csv](/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/summary_seed42_all_folds.csv), [paired_tests_transformers_vs_trackA.csv](/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/paired_tests_transformers_vs_trackA.csv), [significance_paired_bootstrap.csv](/mnt/project-files/trackb-v4/limitations/significance_paired_bootstrap.csv), [hn_vs_threshold_transformers.csv](/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/hn_vs_threshold_transformers.csv), [two_sided_auc.csv](/mnt/project-files/trackb-v4/limitations/two_sided/two_sided_auc.csv), [ext_42.log](/mnt/project-files/trackb-v4/cnn-local/ext_42.log), [self_recognition_normalised.csv](/mnt/project-files/trackb-v4/cross-rewriter/results/self_recognition_normalised.csv).

### Why claim 2 is the one to lead with

Claim 2 survives every check the audit tried. The gain shows up in each fold, for each model, and for every training seed of the plain model. For BanglaBERT full, LoRA and XLM-R, the s42 recipe model beats all three plain seeds on para F1 in every fold (45 of 45 comparisons). Its smallest gain is NB at +.018 F1 and +.020 AUC. Its largest is LoRA at +.402 F1 and +.366 AUC. The big gains (F1 +.10 to +.40, AUC +.09 to +.42) are far larger than the plain model's own seed spread. For BanglaBERT full, that spread is .622 to .695 F1 across seeds 42, 43 and 44 (5 folds), and the recipe model sits at .797 (s42, 5 folds). Training-seed noise cannot explain it.

Two honest notes belong in the methods text, not inside the claim. First, "significant" means a pair-cluster bootstrap over the 1,115 paraphrase pairs. It measures test-sample noise, not training noise. Second, the LoRA baseline is broken: its para AUC is .501, which is chance. So the "+.40" for LoRA overstates what the recipe adds to a working model. Consider phrasing the claim around AUC. AUC needs no cut-off, so it blocks the objection that the F1 gain only reflects a threshold shift. The AUC version is equally consistent: 60 of 60 fold runs.

### Why the false-alarm story always needs a "but"

Hard cases teach the model that short, polished Bangla can be AI. The para set is 90% short texts (under 100 words). So the model starts flagging short human texts too. For BanglaBERT full, false alarms on para-set humans under 100 words rise from 30.6% to 45.8% (s42, 5 folds). Hard negatives push them back. But the audit compared HN with simply moving the HC model's threshold to the same false-alarm level. At the same false-alarm level, transformers with HN catch between 1.0 pts less and 2.9 pts more AI text. Classical models with HN catch 0.0 (NB, p=.82) to 5.0 pts more ([hn_vs_threshold.csv](/mnt/project-files/trackb-v4/limitations/hn_vs_threshold.csv)). So HN works mostly as automatic recalibration of the threshold for short texts. That is a useful finding. It is not proof that HN teaches the model something new.

The BanglaBERT full win on false alarms is fragile too. HN (s42) is at 23.7% FA. Plain s42 is at 29.3%, but plain s44 is also at 23.7% (both 5 folds). Against s44 the win is only -0.1 pts. That is why the novelty sentence above leaves out "BanglaBERT improves on both F1 and false alarms", even though the earlier draft sentence said so.

## Data, splits and code: leak-free, consistent, partly rerunnable

### The dataset is clean but has three built-in confounds

The v4 file has **14,114 rows**: 12,180 main and 1,934 paraphrase, with 6,369 human and 7,745 AI rows ([bangla_clean_v4.csv](/mnt/project-files/track-a-v4/bangla_clean_v4.csv)). The cleaning is logged step by step. It starts from 20,601 rows and drops 6,487, which matches the file exactly ([build notebook](/mnt/project-files/track-a-v4/BanglaRAiDAR_build_dataset_v4.ipynb), [removed_rows_v4.csv](/mnt/project-files/track-a-v4/removed_rows_v4.csv)). The file has zero exact duplicates.

Three confounds need to be named in the thesis. First, **source and label are mixed up**. Only one source file holds both humans and AI; Prothom Alo is human-only, and three AI files are Gemini-only. The thesis already treats this as source bias. Second, **1,280 AI rows have generator "Unknown"**. They sit in training in every fold. If some are Gemini or ChatGPT, part of the held-out generator leaks into training, and this cannot be checked. Third, **the para set is short by design**. The 50-word filter removed 4,680 rows of its source file. What remains is 90.3% under 100 words (median 63), against 15.4% of main texts. So the paraphrase result is partly a short-text result. In addition, 15 of the 819 complete paraphrase pairs are 99% or more identical to their human original. Those "AI" rows are label noise in the hardest test set.

### The splits are sound and reproduce row for row

The audit rebuilt the five folds from the code. The test and validation rows match the saved Track A predictions exactly, for all 15 Track A models ([pred_v4.pkl](/mnt/project-files/track-a-v4/results/pred_v4.pkl)). Each test set is exactly 1:1 human to AI. Near-duplicates (TF-IDF cosine 0.80 or more) are grouped into clusters, and no cluster crosses train and test.

| Fold held out | Train | Validation | Test (AI / human) |
|---|---|---|---|
| Gemini | 6,673 | 741 | 1,500 / 1,500 |
| ChatGPT | 8,989 | 997 | 1,096 / 1,096 |
| DeepSeek | 10,088 | 1,120 | 486 / 486 |
| Grok-4 Fast | 10,551 | 1,171 | 229 / 229 |
| Others | 10,333 | 1,147 | 350 / 350 |

Source: rebuilt from [the Track A notebook](/mnt/project-files/track-a-v4/BanglaRAiDAR_trackA_v4.ipynb), cells 10 and 12.

Two small weak points remain. Grok-4.1 Fast sits in training in the Grok-4 Fast fold, and Grok-4 Fast sits in training in the Others fold, which tests Grok-4.1 Fast. These sibling models make "unseen generator" weaker for those two folds. Also, validation holds only seen generators, so a threshold tuned there does not always carry over. MuRIL's test false alarm at the validation threshold is 0.25 against a 0.05 target ([results_v4.csv](/mnt/project-files/track-a-v4/results/results_v4.csv)).

### The paraphrase set and the hard cases are leak-free

The para set is never trained on. No main row is a near-duplicate of a para-set row; the highest cosine is below 0.5. Para-set humans come from a file that adds no main rows. The hard cases follow a strict rule in every script: a pair is added only if its human source is in that fold's training rows, and Gemini paraphrases are dropped in the Gemini fold ([v4_trackb_run.py](/mnt/project-files/trackb-v4/kaggle/v4_trackb_run.py), [HardCases notebook](/mnt/project-files/trackb-v4/hardcases-colab/HardCases_TopModels_kaggle.ipynb)). Of the 2,570 hard-case pairs, 360 have para-set humans as sources. They are never used, because they are never in training. That matters: 351 of them match the para set closely, so they would leak if used. Hard negatives come only from that fold's training humans.

One design choice must be disclosed. The hard-case snippets are cut to 50 to 90 words, "the length of the hard ChatGPT paraphrases" ([augA.py, in the package](/mnt/project-files/final-package/Thesis_code_and_results.zip)). That is not a leak. But it was chosen while knowing the test set, so say so. Also, 21 human snippets and 8 AI paraphrases still carry reference markers like `[১]` that v4 cleaned out of all main texts. This is a small label cue the hard cases put back.

A reporting point follows from the folds. The para score is a mean over all 5 fold models. In 4 of the 5 folds, ChatGPT (the paraphraser) was seen in training. Only the ChatGPT fold is a clean unseen-generator paraphrase test. The thesis's own Track A notebook calls the ChatGPT-fold models "the fair ones to read here". Report it next to the 5-fold mean.

### The code is consistent, with two exceptions

All scripts copy the same fold builder, metric code and text normaliser. Every saved prediction file has exactly the Track A test and validation rows, with zero mismatches. But two things break "same protocol". First, the teammate's BanglaBERT A, B and D models use their own training loop (mean pooling, batch 32). Plain A scores .620, while Track A BanglaBERT full scores .659 on the same folds ([trackb_results_v4.csv](/mnt/project-files/trackb-v4/trackb_results_v4.csv)). Second, the fold-size check cannot detect a missing normaliser, and the Track A notebook was saved without outputs. So the audit cannot confirm that the normaliser ran in the Track A Colab run.

### Rerunning works for the core, not for the analysis

A reader can rerun Track A, Track B and the HardCases notebook from the package. They cannot rerun the significance and threshold checks for the classical models. Those scripts (sig.py, sig2.py, crit.py, big_tests.py, extra_checks.py) load pickles from a scratchpad folder that is not in the package ([sig.py](/mnt/project-files/trackb-v4/limitations/sig.py), [crit.py](/mnt/project-files/trackb-v4/limitations/crit.py)). No fold models were saved. Four outputs have no script that makes them: matched_fpr_cnn.csv, false_alarm_analysis.txt, the two two-sided tables, and raidar_on_v4_check.txt. The outside Rupa & Roy data was withdrawn by its authors, so that test cannot be rerun. The hard cases cannot be regenerated bit for bit, because augA.py calls Gemini at temperature 0.7 through an API.

**Bottom line on the protocol.** Leak-free: yes, with the "Unknown" rows and Grok siblings as stated caveats. Consistent: yes for folds and metrics, no for the A/B/D training loop and for mixed reporting bases. Rerunnable: yes for the main models, no for several analysis files.

## Does "an AI edits its own text least" hold for all three AIs?

No. The cross-rewriter test asked Gemini, DeepSeek and ChatGPT to rewrite the same short texts (about 350 characters) written by a human, by Gemini, by DeepSeek and by ChatGPT. RAiDAR assumes an AI changes its own text least. The table shows the mean share of graphemes changed (grapheme = one Bangla letter unit). It uses 219 topics where no AI simply copied the text, or 213 for the ChatGPT rows ([distances_3ai.csv](/mnt/project-files/trackb-v4/cross-rewriter/results/distances_3ai.csv)).

| Rewriter | Human text | Gemini text | DeepSeek text | ChatGPT text |
|---|---|---|---|---|
| Gemini | 2.91 | **2.76 (own)** | 2.48 | 1.23 |
| DeepSeek | 2.07 | 1.63 | **0.54 (own)** | 0.23 |
| ChatGPT | 7.87 | 4.19 | 3.51 | **1.32 (own)** |

The order "own text, then other AI text, then human text" holds fully only for ChatGPT (all p<1e-9). Even there it is confounded, because every rewriter edits ChatGPT's text least. Gemini fails: it edits its own text more than it edits ChatGPT's text (p<1e-11), and about as much as DeepSeek's text (p=.14). DeepSeek holds partly: it edits its own text less than human text (p<1e-16) and less than Gemini text (p<1e-11), but it edits ChatGPT's text even less than its own (p=.007).

The weaker statement, "AI text is edited less than human text", does hold for all three rewriters (p<.001). The one exception is DeepSeek on Gemini text (p=.31). In the fair writer-wise test, each AI's edits are divided by its edits on the human original ([self_recognition_normalised.csv](/mnt/project-files/trackb-v4/cross-rewriter/results/self_recognition_normalised.csv)). Only DeepSeek shows a clear self-recognition signal: .27, against .80 for Gemini and .45 for ChatGPT on DeepSeek's text. The ChatGPT gap barely clears zero (CI .01 to .34). Gemini shows none: .98 own, against .86 and .56. ChatGPT is mixed: .19 own, against .43 for Gemini but .12 for DeepSeek.

**Verdict:** "AI text is edited less than human text" generalises across the three AIs. "An AI edits its own text least" does not. The amount of editing follows how polished the source text already is, not who wrote it. Two scope notes apply. The test covers one set of short texts, free chat interfaces and one run. And 81 of 300 DeepSeek paraphrases were dropped as copies. Do not cite cross_rewriter_CI.txt for this result. It comes from the earlier 2-AI round with 142 topics.

## What is new against the 2023 to 2026 literature

The short answer: the benchmark and the false-alarm findings are **new for Bangla, not new as ideas**. The writer-by-rewriter matrix has no direct precedent. No non-English study found both trains for paraphrase robustness and checks false alarms on human text before and after. That gap is the safest novelty claim. The table compares each close prior paper with the thesis.

| Prior work | What it did | What the thesis adds | Must cite for |
|---|---|---|---|
| RADAR, NeurIPS 2023 ([arXiv](https://arxiv.org/abs/2307.03838)) | Trains a paraphraser and a detector against each other, in English | Bangla; hard cases plus a false-alarm audit on human text | Adversarial paraphrase training |
| DIPPER, NeurIPS 2023 ([arXiv](https://arxiv.org/pdf/2303.13408)) | Shows paraphrase drops DetectGPT from 70.3% to 4.6% at 1% FA | Same collapse shown for trained Bangla detectors | Paraphrase breaks detectors |
| OUTFOX, AAAI 2024 ([record](https://consensus.app/papers/details/w:386ac29f-28cc-4b66-ae2a-9d50b44d091b/?utm_source=claude_desktop)) | Adversarial essays as examples; up to +41.3 F1, English | No false-alarm analysis there | Adversarial training |
| RAID, ACL 2024 ([record](https://consensus.app/papers/details/w:e59ff6f6-d39d-4153-9d07-bce2a70ca6bb/?utm_source=claude_desktop)) | 6M+ texts; detectors fooled by attacks and unseen models | Bangla data point | Robustness benchmarks |
| Pangram, 2024 ([arXiv](https://arxiv.org/abs/2402.14873)) | Mines its own false positives and adds AI "mirrors"; FA falls from 2.29% to 0.02%; skips texts under 50 words | One-shot, length-targeted (50 to 90 words) human negatives, equal in number to hard cases, across 10 model types | Hard negative mining |
| DAMAGE, GenAIDetect 2025 ([arXiv](https://arxiv.org/pdf/2501.03437)) | Training on all humanizers "significantly compromised" precision (FA 6.00% vs 3.47%); adds humanized human text as human | Same cost measured on 10 model types, short texts, Bangla; negatives are unedited human text | **Closest prior work** for contributions 3 and 4 |
| Shill & Nandi, 2026 ([arXiv](https://arxiv.org/html/2610.18151)) | Attacking only AI text hides false accusations; RADAR flags 61% of 50-word human texts; English only, no training | Shows the same hidden cost appears when you train on hard cases | One-sided evaluation |
| Kazakh study, 2026 ([arXiv](https://arxiv.org/html/2610.15870)) | mDeBERTa flags 24.4% of 50-word humans vs 7.6% full length; length-matched training fixes part of it | Paraphrase training, not script or length training | Short-text false alarms |
| Janga & Zhan, 2026 ([arXiv](https://arxiv.org/html/2611.10901)) | Per-length calibration holds FA at 5% from 10 to 200 tokens; zero-shot only | Finds HN acts like short-text recalibration inside trained models | Length calibration |
| RAiDAR, ICLR 2024 ([arXiv](https://arxiv.org/pdf/2401.12970)) | Assumes AI rewrites its own text least; English only | Fails in Bangla (AUC .553); full 3x3 writer-by-rewriter test contradicts the assumption | Rewrite detection |
| L2R, ACL 2025 ([ACL PDF](https://www.cs.columbia.edu/~junfeng/papers/learn2rewrite-acl25.pdf)) | Fine-tunes a rewriter to widen the edit gap; English | Bangla negative result | Rewrite detection |
| Panickssery et al., NeurIPS 2024 ([arXiv](https://arxiv.org/abs/2404.13076v1)) | LLMs recognise their own outputs as judges | Tests self-recognition through edit size instead | Self-recognition |
| ARB, 2026 ([arXiv](https://arxiv.org/abs/2607.29539)) | Rewriter always equals writer; detectors miss most LLM-rewritten human text | Full cross-model matrix | Rewrite benchmarks; polish |
| APT-Eval, Findings ACL 2025 ([ACL](https://aclanthology.org/2025.findings-acl.1303)) and Arabic study ([arXiv](https://arxiv.org/pdf/2511.16690)) | Detectors over-flag lightly polished human text | Bangla finds the opposite (AUC about .50), like ARB and the Kazakh study | Polished text |
| Islam et al., ICCIT 2025 ([arXiv](https://arxiv.org/abs/2512.21709)) | Bangla AI paraphrases; fine-tuned models reach about 91% | Paraphrase tested as a held-out shift, not trained-on | **Closest Bangla work**; explain why 91% vs .41 to .66 |
| Rupa & Roy, Data in Brief 2026 ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13814502)) | 4,008 Bangla human/AI-rewritten pairs; only a length baseline (AUC .598) | Trained detectors and an outside check | Bangla data |
| BanglaMGT-Bench, 2026, under review ([GitHub](https://github.com/MIHMahmudEli/banglamgt)) | Bangla, leave-one-generator-out, grouped splits, paraphrase attacks | Near-duplicate clustering, more generators, 13 detectors, recipe | Bangla protocol is not new |
| MahatirTusher model card, 2026 ([HF](https://huggingface.co/MahatirTusher/bangla-ai-text-detector)) | BanglaBERT, leave-one-generator-out, 95.04% unseen-AI recall; no paraphrase test | Paraphrase gap; supports .93 to .99 as plausible | Bangla protocol is not new |
| BanglaAiDetect ([Zenodo](https://zenodo.org/records/17225481)), BanglaDetect ([GitHub](https://github.com/shaon5775/BanglaDetect)) | Bangla corpora and zero-shot tests; no paraphrase training | Paraphrase training plus false-alarm audit | Bangla resources |
| IndicDetect ([arXiv](https://arxiv.org/pdf/2608.29919)), DetectRL-X ([arXiv](https://arxiv.org/pdf/2605.15518)), TRIDENT ([arXiv](https://arxiv.org/pdf/2610.41232)) | Non-English attack tests, no Bengali, no robust training | Bangla, with training and false-alarm audit | Multilingual context |

Four citation fixes follow from the literature check. L2R is ACL 2025. DAMAGE appeared at the GenAIDetect 2025 workshop. Tasnim & Khondoker (IEEE QPAIN 2026) appears to use English data, so do not cite it as Bangla work ([BRAC](https://dspace.bracu.ac.bd/items/14fd7e87-9e13-42e5-accf-350a65c5768b)). Shill & Nandi is English-only and trains no models.

The novelty notes proposed a longer sentence that ends "so that BanglaBERT improves on both paraphrase F1 and false-alarm rate". It also says "among the first in any language". Both parts go too far. The BanglaBERT false-alarm win depends on the baseline seed. DAMAGE already did a version of the "both sides" check in English. The shorter sentence at the top avoids both problems. If a longer version is wanted, use this one. Every part of it holds: "Across ten detector families, paraphrase hard cases raised paraphrase detection for all ten and false alarms on short human texts for nine; adding an equal number of short human hard negatives lowered those false alarms again for all ten, mostly by recalibrating the decision threshold." Cite DAMAGE, Pangram, Shill & Nandi, Janga & Zhan and the Kazakh study in the same paragraph.

## Fix before submission

**Wrong statements in the README and WHERE_IS_WHAT.md** ([package README](/mnt/project-files/final-package/Thesis_code_and_results.zip), [WHERE_IS_WHAT.md](/mnt/project-files/WHERE_IS_WHAT.md)):

1. "13 models, 137 runs": 137 counts transformer runs only. The total is 187 test runs (137 transformer plus 50 classical).
2. "Paraphrase only .39 to .66": write .41 to .66 (3-seed mean where available, 5 folds, without the @512 runs).
3. "Every Q3 script checks that its fold sizes equal Track A's": false for v4_proposed.py, run_ts.py and the external job. Also say the check covers sizes only.
4. "Every main gain is significant (p < .001)": false. HC to HN F1 is not significant for LR (p=.056) or RF (p=.60) and is worse for NB. B to D is p=.008. The LoRA false-alarm rise under HC is not significant.
5. "2,576 hard-case pairs": the file has 2,600 rows, 2,576 marked ok, and 2,570 used.
6. "CNN + hard cases catches 20.8% at 5% false alarms vs best Track A 15.8%": 20.8% is an oracle 3-seed mean. Track A BanglaBERT full is 14.4% (3-seed mean) or 19.4% (s42). Pick one basis or drop the line.
7. WHERE_IS_WHAT.md stars the v7 notes as "the ONE full study-notes doc", but v8 is newer and is the one in the package.
8. WHERE_IS_WHAT.md calls bangla_clean_14,150.csv the v3 data; that file has 14,133 rows.
9. WHERE_IS_WHAT.md says the Kaggle notebook ran the CNN for 3 seeds. The teammate's CNN is seed 42 only. The 3-seed CNN runs come from the local CPU runs.

**Mixed bases to separate:**

1. BanglaBERT full plain is AUC .713 and FA 28% as a 3-seed mean, but AUC .715 and FA 29.3% at s42 (5 folds). The recipe comparison uses s42. Never mix them in one sentence.
2. Table 4 lists "BanglaBERT (full) @512" at .691 as the best paraphrase F1. That is one run on one fold (Gemini, s42), placed next to 5-fold means. Move it to a footnote or label it.
3. Two different seed-42 char-CNN runs exist (Kaggle GPU and local CPU). Per fold they differ by up to .062 F1, though both average .535 over 5 folds. Name which one each table uses (trackb_results_v4.csv uses the CPU run).
4. "Hard cases help BanglaBERT" has two baselines: A at .620 (own loop, 3-seed mean) and Track A at .659 (s42). Do not call them the same protocol.
5. Cross-rewriter numbers: use the 219-topic no-copy table, or the full-set numbers, but not both in one sentence.

**Oracle threshold wording.** Every "caught at 5% FA" number on the para set uses a cut-off picked on the para-set humans themselves. Rename it "caught at 5% false alarms (oracle threshold, upper bound)". Say in the methods that no validation-set threshold was applied to the para set. Apply the same label to the HN-vs-threshold comparison in crit.py.

**Claim wording to change:** replace "false alarms back down" with "false alarms lower than hard cases alone on 10 of 10 models, and lower than the plain model on 3 of 10". Drop "normal-test F1 drops under 1 pt" for LoRA (it drops 1.5). Add "Gemini fold up to -6.7 pts" wherever normal-test cost is mentioned. State that polished-text AUC compares polished human with original human.

**Disclose in the methods:** snippet length chosen to match the para set; the 21 leftover reference markers in hard cases; the 1,280 "Unknown" AI rows; the Grok sibling overlap; that the 5-fold para mean includes 4 folds where ChatGPT was seen (and give the ChatGPT-fold number too); and why Islam et al. report about 91% while the thesis reports .41 to .66.

**Files to copy into the package:**

1. Track A pred_v4.pkl.
2. The classical hard-case prediction pickle (now only at `scratchpad/hc/cls/state_v4_hardcases.pkl`).
3. The HN pickles from `scratchpad/proof/`, plus `scratchpad/final_kaggle/data/state.pkl` and `trackA_pred_v4.pkl`, then change sig.py, sig2.py, crit.py, big_tests.py and extra_checks.py to use package paths.
4. model_lime weights (needed by bb_ts.py and bb_ext.py).
5. The raw 20,601-row CSV (needed by the build notebook), or a note on where to get it.
6. Scripts that make matched_fpr_cnn.csv, false_alarm_analysis.txt and the two two-sided tables, or a note that they were made by hand.
7. augmap.b64 inside the inputs zip, or a README line saying to copy it into OUT before running `v4_trackb_run.py` from the command line.
8. Fix the hard-coded scratchpad paths in the .sh files.
9. Record which checkpoint made ext_bb.csv, or drop those BanglaBERT outside scores.

## What was never done (limitations)

These gaps cannot be fixed by rewording. List them as limitations.

1. **One paraphraser at test time.** The para set is ChatGPT only. No test used BanglaT5, back-translation or Gemini paraphrases as unseen test attacks. No generation prompt or model version was recorded for the 1,038 ChatGPT rewrites.
2. **One seed for most of the recipe.** The transformer and classical HC and HN runs, the ablations, the two-sided test and the outside test are all seed 42 only. Only the char-CNN recipe and BanglaBERT A/B/D have 3 seeds. Training noise for the recipe itself is unmeasured.
3. **One split seed.** The folds are fixed by seed 42, so split-to-split variation is unknown.
4. **No real operating point on the para set.** Para-set results exist only at 0.5 and at the oracle threshold.
5. **No human check of paraphrase labels.** Fifteen "AI" rewrites are 99% or more identical to their human source.
6. **Length is not separated from paraphrase.** The para set is 90% under 100 words; the main set is 15%. Part of the collapse may be a length effect.
7. **Generator purity cannot be verified.** The 1,280 "Unknown" AI rows and the 8 raw source files cannot be checked; the merge step cannot be audited.
8. **No saved fold models.** Only one BanglaBERT model (Grok-4 Fast fold, s42) was kept.
9. **The outside test is thin.** It covers the char-CNN only, its data is withdrawn, and the hard cases did not transfer.
10. **The two-sided test is not an unseen-generator test.** Its texts average 35 words, below the 50-word training minimum. Its models saw Gemini and DeepSeek in training. Only 142 of 200 DeepSeek paraphrases exist.
11. **The cross-rewriter test is small.** It uses 3 AIs, one set of about 350-character texts, free chats and one run.
12. **Missing confidence intervals.** None is saved for the RAiDAR AUC, the normal-test F1 changes or the polish AUCs.
13. **The normaliser run is unconfirmed** for the Track A Colab run.
14. **Unread literature.** Before submission, check the full texts of arXiv 2611.39357 (transformation-based multilingual detection), 2502.04528 (group-adaptive thresholds), 2601.21895 and 2510.16573 (Urdu), plus the Islam et al. full text. Re-check Liang et al. 2023, M4, M4GT-Bench and SemEval-2024 Task 8 from the original papers.

## Conclusion

The thesis is stronger than its own README says, and weaker than its draft novelty sentence says. Its real contribution is not "a detector that beats paraphrase". With the full recipe, the para-set catch rate is still at most 35% at a 5% oracle false-alarm rate (s42, 5 folds). The contribution is a clear, leak-free demonstration of a trade-off. Training on paraphrase hard cases reliably improves how well every model ranks paraphrased AI text. That same training quietly raises false alarms on short human writing, which one-sided evaluation would never show. Short human negatives remove much of that cost, mostly by acting as a built-in threshold correction. The RAiDAR and cross-rewriter results add a second, separate lesson: in Bangla, how much an AI edits a text says more about how polished the text is than about who wrote it.

For the defence, lead with the ranking claim, because no seed, fold or model breaks it. Present the false-alarm results as a measured cost and a partial fix, not a win. Cite DAMAGE and Shill & Nandi before a reviewer does. The single most useful extra experiment would test the recipe on a second, unseen paraphraser. That one result would turn the strong claim from "on ChatGPT paraphrases" into a general one.
