# Data, splits and code audit: "Paraphrase-Robust Detection of AI-Generated Bangla Text"

Audit date: 7 Dec 2026. Method: read-only audit of /mnt/project-files/. Every count below was recomputed with pandas or read from code unless tagged otherwise. Tags: **[DATA]** = recomputed from data files; **[CODE]** = read in the code; **[REPRO]** = I re-ran the split code and compared it with the saved predictions; **[STATED]** = only stated in a README, notes or a comment, not verified. No web sources were used; the "sources" are file paths. The audit scripts are in /tmp/claude-0/-home-user/63f2e648-8eba-5c13-9082-845e448af74e/scratchpad/audit/scripts/ (folds.py, overlap.py, hc.py, hc2.py, safepkl.py). All .pkl files were loaded with a restricted unpickler that allows only pandas, numpy and a few builtins.

## 1. Dataset v4: composition, cleaning, dedup, length

### Takeaway
The v4 file has 14,114 rows: 12,180 `main` and 1,934 `paraphrase`. It holds 6,369 human and 7,745 AI rows. The cleaning steps are transparent and logged. Exact duplicates were removed in the build; near-duplicates are handled only at split time, through clusters. The paraphrase subset is very short: 90.3% of it is under 100 words, against 15.4% of `main`. Also, 1,280 AI rows have generator "Unknown" and are trained on in every fold, so their source is unknown.

### Cited Findings
- **[DATA]** 14,114 rows: main 12,180 (human 5,473, AI 6,707) and paraphrase 1,934 (human 896, AI 1,038 all labelled ChatGPT). Totals: human 6,369, AI 7,745. — [bangla_clean_v4.csv](/mnt/project-files/track-a-v4/bangla_clean_v4.csv)
- **[DATA]** AI rows in `main` by generator: Gemini 3,266, Unknown 1,280, ChatGPT 1,096, DeepSeek 486, Grok-4 Fast 229, Claude AI 103, Kimi K2.5 100, GLM 4.7 60, Grok-4.1 Fast 42, Qwen 3 Max 29, Copilot 16. — [bangla_clean_v4.csv](/mnt/project-files/track-a-v4/bangla_clean_v4.csv)
- **[DATA]** Sources. Human `main` texts come from Bangla_AI_HUMAN_Text_For_Classification.xlsx (2,994) and data_v2.csv Prothom Alo (2,479). AI `main` texts come from Bangla_AI_HUMAN (2,817), bangladesh_gemini_clean.xlsx (1,101), ai_dataset_cleaned.csv (1,275), AI_news_dataset.xlsx (927), Dataset_gemini_2.pdf (399) and Dataset_gemini_ELT.pdf (188). The paraphrase subset is all from merge_dataset_V2_1.csv. Of the 1,280 "Unknown" rows, 1,275 come from ai_dataset_cleaned.csv, 4 from AI_news and 1 from bangladesh_gemini. — [bangla_clean_v4.csv](/mnt/project-files/track-a-v4/bangla_clean_v4.csv)
- **[DATA]** Only Bangla_AI_HUMAN has both classes. Prothom Alo is human-only, and four files are AI-only, three of them Gemini-only. Source and label are therefore confounded, which the thesis treats as "source bias" (table5). — [cleaning_funnel_v4.csv](/mnt/project-files/track-a-v4/cleaning_funnel_v4.csv)
- **[CODE]+[DATA]** The cleaning steps, in order:
  1. Label fixes: 1 row relabelled AI→human (an Ittefaq article); 6 unlabelled rows set to AI with generator "Unknown".
  2. Text normalisation (14 rules): NFC, HTML tags, URLs, Ittefaq bylines (1,959 human texts), "আরও পড়ুন" lines (1,491 human), reference markers (108 human, 10 AI), quotes unified (3,301 human / 2,272 AI), and others.
  3. PDF repair on the two Gemini PDF files (579 AI texts).
  4. Filters: broken word left (12 human dropped), more than 30% Latin script (17), fewer than 50 words (6,314; 4,680 of these from merge_dataset_V2_1).
  5. Exact dedup: 126 exact duplicates, plus 18 AI copies of a human text (the human copy is kept).

  20,601 − 6,487 dropped = 14,114, which matches the file. — [BanglaRAiDAR_build_dataset_v4.ipynb](/mnt/project-files/track-a-v4/BanglaRAiDAR_build_dataset_v4.ipynb); [removed_rows_v4.csv](/mnt/project-files/track-a-v4/removed_rows_v4.csv) (6,494 log entries = 6,487 drops + 7 relabels); [boilerplate_report_v4.csv](/mnt/project-files/track-a-v4/boilerplate_report_v4.csv)
- **[DATA]** The build removes only exact duplicates; the saved file has 0 exact duplicate texts. Near-duplicates (TF-IDF word 1–2-gram cosine ≥ 0.80) are clustered at split time. 803 main rows sit in multi-row clusters, 0 clusters mix human and AI, and 0 main rows share a cluster with a paraphrase row. — recomputed with the Track A clustering code ([BanglaRAiDAR_trackA_v4.ipynb](/mnt/project-files/track-a-v4/BanglaRAiDAR_trackA_v4.ipynb), cell 10)
- **[DATA]** Length (words; every text has at least 50 words because of the filter):

  | Group | Under 100 words | Share | Median (words) |
  |---|---|---|---|
  | All | 3,621 of 14,114 | 25.7% | 182 |
  | Main | 1,875 of 12,180 | 15.4% | 206 |
  | Main, human | 553 | 10.1% | — |
  | Main, AI | 1,322 | 19.7% | — |
  | Paraphrase | 1,746 of 1,934 | 90.3% | 63 |
  | Paraphrase, human | 801 of 896 | 89.4% | — |
  | Paraphrase, AI | 945 of 1,038 | 91.0% | — |

  The paraphrase set has a maximum of 302 words. Main AI generators are much shorter than main humans: ChatGPT median 119, DeepSeek 98, Grok-4 Fast 96, human 251. — [bangla_clean_v4.csv](/mnt/project-files/track-a-v4/bangla_clean_v4.csv)
- **[DATA]** Pairing in the paraphrase subset:
  - 819 complete pairs.
  - 219 AI rows whose human original was dropped (pair_sim is empty).
  - 77 human rows whose AI rewrite was dropped.
  - Pair similarity (char TF-IDF cosine): mean 0.736. 107 of the 819 rewrites have pair_sim ≥ 0.90, 51 have ≥ 0.95 and 15 have ≥ 0.99. So some "AI" rows are almost identical to their human original, which is label noise in the hardest set.

  — [bangla_clean_v4.csv](/mnt/project-files/track-a-v4/bangla_clean_v4.csv)
- **[STATED]** The paraphrase AI rows are "ChatGPT rewrites" of the human row above them. The data only shows the `AI` column value "ChatGPT" from the raw merged file; no generation log exists. — [build notebook, cell 0/12](/mnt/project-files/track-a-v4/BanglaRAiDAR_build_dataset_v4.ipynb)

### Inferences
- The 50-word filter removed 4,680 of the 6,642 merge_dataset rows, so the paraphrase set that remains is short by construction. The paraphrase result is therefore partly a short-text result, because 90% of the paraphrase humans are shorter than 90% of the main humans.
- "Unknown" AI rows (about 1,150–1,170 in every fold's training set) could come from Gemini or ChatGPT. If they do, part of the held-out generator leaks into training. This cannot be checked.

### Gaps
- The 8 raw source files are not in the project, only the merged 20,601-row CSV, so the merge step cannot be audited.
- The generator of ai_dataset_cleaned.csv (1,275 rows) is undocumented.

## 2. Splits: leave-one-generator-out, clusters, validation, fold sizes, threshold

### Takeaway
The fold sizes in the brief are confirmed exactly. I rebuilt the folds from the code, and the test and validation memberships match the saved Track A predictions row for row. Every test set is exactly balanced 1:1. The main metrics are computed at a fixed 0.5 threshold. The validation threshold (95th percentile of validation-human scores) appears only in extra test-split columns, and never on the paraphrase set.

### Cited Findings
- **[CODE]** Fold definitions: Gemini; ChatGPT; DeepSeek; Grok-4 Fast; Others = Kimi K2.5 + Claude AI + GLM 4.7 + Grok-4.1 Fast + Qwen 3 Max + Copilot. Settings: NEARDUP_THRESHOLD = 0.80 (word 1–2-gram TF-IDF over all 14,114 texts, connected components), MAX_TEST_AI = 1,500, VAL_FRAC = 0.10, SEED = 42. — [BanglaRAiDAR_trackA_v4.ipynb cells 3, 10, 12](/mnt/project-files/track-a-v4/BanglaRAiDAR_trackA_v4.ipynb)
- **[CODE]** How `make_fold` builds a fold:
  - Test = held-out-generator AI (sampled by cluster when there are more than 1,500) + about the same number of humans, sampled by cluster.
  - All held-out-generator AI rows, including unused ones, are removed from training.
  - Training rows that share a cluster with a test row or a paraphrase row are dropped.
  - Validation = 10% of the remaining clusters, per label.
  - "Unknown" rows are never tested.

  — [same notebook, cell 12](/mnt/project-files/track-a-v4/BanglaRAiDAR_trackA_v4.ipynb)
- **[REPRO]** Fold sizes (train / val / test):

  | Fold | Train | Val | Test |
  |---|---|---|---|
  | Gemini | 6,673 | 741 | 3,000 |
  | ChatGPT | 8,989 | 997 | 2,192 |
  | DeepSeek | 10,088 | 1,120 | 972 |
  | Grok-4 Fast | 10,551 | 1,171 | 458 |
  | Others | 10,333 | 1,147 | 700 |

  The test and validation index sets equal those in pred_v4.pkl for all 15 Track A models, and `n_train` in results_v4.csv matches. — [pred_v4.pkl](/mnt/project-files/track-a-v4/results/pred_v4.pkl), [results_v4.csv](/mnt/project-files/track-a-v4/results/results_v4.csv)
- **[REPRO]** Test balance: Gemini 1,500 AI / 1,500 human; ChatGPT 1,096/1,096; DeepSeek 486/486; Grok 229/229; Others 350/350. Exactly balanced. — pred_v4.pkl
- **[REPRO]** Training composition:
  - Gemini fold: 3,097 AI / 3,576 human. The other 1,766 Gemini AI texts are used nowhere.
  - ChatGPT fold: 2 training rows dropped for sharing a cluster with the test set.
  - Validation sets hold only seen generators (for example Gemini-fold val = 344 AI / 397 human), so the threshold is tuned on seen-generator data.

  — recomputed
- **[REPRO]** Sibling-generator overlap: Grok-4.1 Fast (37–38 rows) is in training in the Grok-4 Fast fold, and Grok-4 Fast (201) is in training in the Others fold, whose test set contains Grok-4.1 Fast. — recomputed
- **[CODE]** Threshold rules:
  - `evaluate()` reports acc, macro_f1, fpr and ai_rec at thr = 0.5.
  - `record()` also sets `val_thr` = the 95% quantile of validation-human probabilities and reports `test_fpr_at_val_thr`, `test_tpr_at_val_thr` and `macro_f1_at_val_thr` for the test split only.
  - The paraphrase split is evaluated only at 0.5, plus `tpr_at_5fpr_oracle`.

  — [notebook cell 14](/mnt/project-files/track-a-v4/BanglaRAiDAR_trackA_v4.ipynb)
- **[DATA]** The validation threshold does not transfer for every model. Mean test FPR at the validation threshold (target 0.05) is 0.25 for MuRIL (full), against 0.038–0.060 for the others. — [results_v4.csv](/mnt/project-files/track-a-v4/results/results_v4.csv)
- **[CODE]** Bootstrap CIs resample test rows at the 0.5 threshold, 1,000 times. — notebook cell 14

### Inferences
- The split protocol is sound and deterministic. The main risks are the "Unknown" rows and the Grok-4 / Grok-4.1 sibling overlap, which make the "unseen generator" claim weaker for the Grok-4 Fast and Others folds.
- The 0.5-threshold metrics are not tuned on test. The headline paraphrase metrics are at 0.5, so they make no use of the validation operating point.

### Gaps
- The Track A notebook was saved without outputs, so its printed fold table and normaliser message cannot be checked from the notebook. The reproduction above confirms the folds, but not that the BUET normaliser was applied in the Colab run (see section 5).

## 3. Paraphrase set: provenance, evaluation, exclusion from training

### Takeaway
The paraphrase set is never trained on. No `main` row is a near-duplicate of a paraphrase row: the maximum cosine is below 0.5, and the largest 8-word shingle overlap is 21% for one row. The cluster exclusion therefore removes 0 rows, and there is no leakage of the paraphrase set into training in any fold. Its AI side is ChatGPT, and ChatGPT is a training generator in 4 of the 5 folds.

### Cited Findings
- **[CODE]** `para = ALL[subset=='paraphrase']` is never part of `make_fold`. Every model in every fold scores the whole 1,934-row set. The same 1,934 indices are in every saved paraphrase prediction. — [Track A notebook cells 6, 14, 22](/mnt/project-files/track-a-v4/BanglaRAiDAR_trackA_v4.ipynb); [REPRO] pred_v4.pkl and all Track B pkls
- **[DATA]** Main rows sharing a cluster with a paraphrase row: 0. Paraphrase rows with any main row at TF-IDF cosine ≥ 0.5: 0 of 896 human and 0 of 1,038 AI. Paraphrase rows sharing at least one 8-word shingle with a train or val row: 11–13 per fold, none above 30% of their shingles; the maximum is 21% (1 row). — recomputed (overlap.py)
- **[DATA]** Paraphrase-set humans come from merge_dataset_V2_1.csv only. That file contributes no `main` rows, so a paraphrase-set human text or its source cannot be in training. — [bangla_clean_v4.csv](/mnt/project-files/track-a-v4/bangla_clean_v4.csv)
- **[CODE]** Results are reported as the mean over all 5 fold models. summarise_v2.py and the package README say "Paraphrase numbers are means over all 5 folds", and Track A cell 27 also shows a ChatGPT-fold-only view. — [summarise_v2.py](/mnt/project-files/trackb-v4/kaggle/summarise_v2.py); [Track A notebook cell 27](/mnt/project-files/track-a-v4/BanglaRAiDAR_trackA_v4.ipynb)
- **[DATA]** ChatGPT `main` texts are in training in the Gemini, DeepSeek, Grok and Others folds (982, 956, 969 and 978 rows). — recomputed

### Inferences
- The all-fold paraphrase mean mixes 4 folds where the paraphrasing generator (ChatGPT) was seen in training with 1 fold where it was not. The ChatGPT-fold-only number is the clean unseen-generator paraphrase test. The thesis's own Track A notebook says the ChatGPT-fold models are "the fair ones to read here".

### Gaps
- There is no record of the prompt or model version used to make the 1,038 ChatGPT rewrites.

## 4. Hard cases and hard negatives

### Takeaway
2,570 hard-case pairs are mapped to v4: BanglaT5 paraphrase 988, back-translation 983, Gemini paraphrase 599. In every audited training script, a pair is added only when its source human row is in that fold's TRAIN index, and gemini_para is dropped in the Gemini fold. 360 of the 2,570 sources are paraphrase-subset humans; they are never used, because they are never in TRAIN. The texts that are added have no near-duplicate in any test set or in the paraphrase set. Hard negatives come only from that fold's training humans.

### Cited Findings
- **[DATA]** hardcase_pairs_all.csv has 2,600 rows, 2,576 with ok = True (backtranslation 986, banglat5 991, gemini 599). augmap.b64 maps 2,570 of them to v4 rows (6 sources were dropped in v4 cleaning). hardcases_v4.csv holds the same 2,570 (v4_row, method, paraphrase, snippet) tuples. — [hardcase_pairs_all.csv](/mnt/project-files/trackb-v4/inputs/hardcase_pairs_all.csv), [augmap.b64](/mnt/project-files/trackb-v4/inputs/augmap.b64), [hardcases_v4.csv](/mnt/project-files/trackb-v4/hardcases-colab/hardcases_v4.csv)
- **[DATA]** Mapping check: all 2,570 mapped rows are human. 2,210 are `main` (Bangla_AI_HUMAN 1,226, Prothom Alo 984) and 360 are `paraphrase` (merge_dataset_V2_1). Each source is used once. The snippet is an exact substring of the mapped v4 text in 1,718 of 2,570 cases; 2,462 share at least 80% of 5-word shingles; 1 shares less than 50%. — recomputed (hc.py)
- **[CODE]** Who made the hard cases (augA.py, a teammate's Kaggle script on the old 14,133-row v3 data): BanglaT5 `csebuetnlp/banglat5_banglaparaphrase`; back-translation with `banglat5_nmt_bn_en` and `banglat5_nmt_en_bn`; Gemini `gemini-3.8-flash` at temperature 0.7 through the API. Humans were sampled from all human rows, without regard to fold. The snippet is 50–90 words, "the length of the hard ChatGPT paraphrases". — [augA.py in final package](/mnt/project-files/final-package/Thesis_code_and_results.zip) (3_Q3…/a_hard_case_set_builder_teammate/augA.py)
- **[CODE]** Train-only rule: `AUG[AUG.v4_row.isin(train.index)]`, with gemini_para removed when the fold is Gemini. The rule is the same in v4_trackb_run.py `with_aug`, v4_cnn_ablation.py `allowed`/`pick`, HardCases_TopModels_kaggle.ipynb `with_hard`, and the classical script. — [v4_trackb_run.py](/mnt/project-files/trackb-v4/kaggle/v4_trackb_run.py); [HardCases_TopModels_kaggle.ipynb](/mnt/project-files/trackb-v4/hardcases-colab/HardCases_TopModels_kaggle.ipynb)
- **[REPRO]** Pairs added per fold (these also match the run logs):

  | Fold | Pairs | Breakdown |
  |---|---|---|
  | Gemini | 1,087 | bt 550, t5 537, gemini 0 |
  | ChatGPT | 1,586 | — |
  | DeepSeek | 1,806 | — |
  | Grok-4 Fast | 1,916 | — |
  | Others | 1,851 | — |

  Sources excluded because they fall in val: 147 / 172 / 196 / 194 / 204 (Gemini / ChatGPT / DeepSeek / Grok / Others). In test: 646 / 452 / 208 / 100 / 155. — [bert0.log](/mnt/project-files/trackb-v4/bert-kaggle/bert0.log), [cnn_42.log](/mnt/project-files/trackb-v4/cnn-local/cnn_42.log)
- **[DATA]** Overlap of added texts with evaluation data, as max TF-IDF cosine:
  - Snippets vs fold test rows: at most 0.614; at most 1 snippet per fold is ≥ 0.5; none is ≥ 0.8.
  - Paraphrases vs test rows: at most 0.37.
  - All added texts vs the paraphrase set: at most 0.32.

  The 360 unused paraphrase-subset sources do match the paraphrase set (351 snippets at ≥ 0.8), which confirms they would leak if they were ever added. — recomputed (hc2.py)
- **[CODE]** Hard negatives (HN):
  - Taken from `train[(label==0) & ~index.isin(pair sources)]`.
  - Cut to whole sentences until at least 50 words, capped at 90 words.
  - The number equals the number of pairs.
  - Sampled with `random_state=42` (the same in every training seed).
  - Same code in v4_cnn_ablation.py (HN), the HardCases notebook (raw+hard+hn) and run_ts.py.
  - n_train confirms it: Gemini hard + hn = 8,847 + 1,087 = 9,934.

  — [v4_cnn_ablation.py](/mnt/project-files/final-package/Thesis_code_and_results.zip); [results_hardcases.csv](/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/results_hardcases.csv)
- **[DATA]** Residual v3 boilerplate in the hard cases. After the BUET normaliser, 21 snippets (label human) and 8 paraphrases (label AI) still contain reference markers like `[১]`, which v4 removed from all main texts (0 left). 8 snippets and 8 paraphrases still contain "আরও পড়ুন". — recomputed

### Inferences
- The hard-case rule is leak-free in every fold.
- The snippet length was chosen to match the evaluation paraphrase set. That is a design choice made with knowledge of the test set, not a leak, but it should be disclosed.
- The 21 reference markers are a small label cue that the hard cases put back. Small, but against the spirit of the v4 cleaning.

### Gaps
- augA.py needs a Gemini API key, the v3 file and Kaggle, and Gemini runs at temperature 0.7, so the pairs cannot be regenerated bit-for-bit. The saved CSV is the only record.

## 5. Code consistency: folds, normaliser, metrics, oracle metric

### Takeaway
All scripts copy the same fold builder, metric code and BUET normaliser. Every saved prediction file has exactly the Track A test and validation indices. `tpr_at_5fpr_oracle` and the "caught at 5% false alarms" numbers in sig.py, crit.py, big_tests.py and the summaries all use a threshold set on the evaluation set itself. That is an oracle, and it should not be presented as a deployable operating point.

### Cited Findings
- **[REPRO]** Test and val index membership equals Track A, with 0 mismatches, in:
  - bert-kaggle/pred_v4_proposed_ALL.pkl (200 test/val keys)
  - cnn-local pred_v4_proposed_cnn_42 and _43
  - pred_v4_proposed_abl_HN
  - abl_S_* and abl_F25… (ablation predictions)
  - hardcases-colab/results/kaggle/state_v4_hardcases.pkl (100 keys)

  — files in /mnt/project-files/trackb-v4/
- **[REPRO]** The fold-size guard (EXPECT assert) cannot detect a missing normaliser. Folds built with and without the BUET normaliser are identical in size and membership. — recomputed (folds_nonorm.py)
- **[CODE]** Normaliser:
  - Track B scripts, the HardCases notebook and run_ts.py apply the BUET normaliser, with an emoji-patch fallback.
  - The Track A notebook applies it, but if the import fails it silently sets `USE_BUET_NORMALIZER=False`. Its outputs were not saved, so this cannot be confirmed.
  - The Track B logs print "BUET normalizer applied".
  - The teammate's v4_proposed.py, which produced the BanglaBERT A/B/D numbers, has no fold assert; its log shows matching sizes.

  — [v4_proposed.py](/mnt/project-files/trackb-v4/bert-kaggle/v4_proposed.py), [bert0.log](/mnt/project-files/trackb-v4/bert-kaggle/bert0.log)
- **[CODE]** Metric definitions (identical copies in all scripts):
  - macro-F1 = mean of human and AI F1 at 0.5.
  - fpr = share of humans predicted AI at 0.5. On the paraphrase split this is the false-alarm rate on the 896 paraphrase humans.
  - roc_auc from sklearn.
  - `tpr_at_5fpr_oracle = np.interp(0.05, roc_curve(y, p))` on the same evaluated set.

  — [v4_trackb_run.py](/mnt/project-files/trackb-v4/kaggle/v4_trackb_run.py), Track A cell 14, HardCases notebook cell 12
- **[CODE]** Oracle use in the analysis scripts:
  - sig.py and sig2.py: `caught_at_5FA` uses `thr = quantile(paraphrase-set human scores, .95)`.
  - crit.py (A) moves the hard-only model to the same false-alarm rate with a threshold "chosen (oracle, on the same test humans)".
  - big_tests.py uses `roc_curve` interpolation on the paraphrase set.

  — [sig.py](/mnt/project-files/trackb-v4/limitations/sig.py), [crit.py](/mnt/project-files/trackb-v4/limitations/crit.py)
- **[CODE]** Protocol differences between "same-protocol" runs:
  - Track B BanglaBERT A/B/D: own loop, mean pooling, batch 32, fixed 3 epochs.
  - Track A BanglaBERT: HF Trainer, standard classification head, batch 16, 3 epochs.
  - The CNN picks its best of 6 epochs on validation macro-F1.
  - The external-test job and run_ts.py use a random or cluster validation split over all `main` rows, not the folds.

  — v4_trackb_run.py, Track A cell 21, [run_ts.py](/mnt/project-files/trackb-v4/limitations/two_sided/run_ts.py)
- **[CODE]** sig.py bootstraps over paraphrase pairs (2,000 resamples) on mean predictions over fold × seed. It does not model training-seed variance, and the classical models have 1 seed. — sig.py
- **[DATA]** Not every gain is significant. hard → +HN on paraphrase F1: LR +0.008 (p = .056), RF +0.005 (p = .60), NB −0.011. B → D: +0.006 (p = .008). — [significance_paired_bootstrap.csv](/mnt/project-files/trackb-v4/limitations/significance_paired_bootstrap.csv)

### Inferences
- "Same folds" is true and verified by membership, not only by sizes.
- "Same protocol" does not hold for the BanglaBERT A/B/D model family, because the training code is different.
- Every number labelled "caught at 5% FPR" or "caught@5%FPR" on the paraphrase set is an oracle upper bound.

### Gaps
- I could not confirm the normaliser in the Track A Colab run from saved outputs.

## 6. Seeds and comparisons on mixed bases

### Takeaway
Three seeds (42, 43, 44) exist only for:
- Track A's six base transformer configs on raw text
- Track B's BanglaBERT A, B and D
- the CNN plain and +hard-case runs
- the CNN with hard negatives

Everything else is seed 42 only. Several headline comparisons mix bases.

### Cited Findings
- **[DATA]** Track A seeds:
  - BanglaBERT, XLM-R and DistilBERT, LoRA and full, raw text: 3 seeds × 5 folds.
  - Sagor-BERT, MuRIL, IndicBERT v2, all masked runs, lenmatch runs and classical models: seed 42 only.
  - "@512" runs: 1 run each, Gemini fold, seed 42.
  - Counts: 187 test runs = 137 transformer + 50 classical.

  — [results_v4.csv](/mnt/project-files/track-a-v4/results/results_v4.csv)
- **[DATA]** Track B seeds:
  - trackb_results_v4.csv: 9 models × 5 folds × 3 seeds.
  - The ablation is seed 42 only. Its "Gemini only (354 pairs)" condition covers 4 folds (no Gemini fold), while the other sources cover 5.
  - Hard cases on the top 5 transformers and on the 4 classical models: seed 42 only.
  - Two-sided and external tests: one seed-42 model each.

  — [trackb_results_v4.csv](/mnt/project-files/trackb-v4/trackb_results_v4.csv), [ablation_seed42_all.csv](/mnt/project-files/trackb-v4/cnn-local/ablation_seed42_all.csv), [results_hardcases.csv](/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/results_hardcases.csv)
- **[DATA]** table4_paraphrase.csv and table2_overall_metrics.csv list "BanglaBERT (full) @512" (paraphrase F1 0.691, the best in table4) and "XLM-R @512". Each is one Gemini-fold run, placed next to 5-fold or 15-run means. — [table4_paraphrase.csv](/mnt/project-files/track-a-v4/results/table4_paraphrase.csv)
- **[DATA]** README claim: "CNN + hard cases catches 20.8% … at 5% false alarms vs best Track A 15.8%". The 20.8% is an oracle, 3-seed mean.
  - Track A BanglaBERT (full) is 14.4% as a 3-seed mean, but 19.4% at seed 42.
  - BanglaBERT @512 (1 run) is 23.1%.
  - BanglaBERT full + hard cases (seed 42) is 39.8%.

  So the 15.8% "best" depends on which basis is chosen. — [results_v4.csv](/mnt/project-files/track-a-v4/results/results_v4.csv), [summary_seed42_all_folds.csv](/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/summary_seed42_all_folds.csv), [package README](/mnt/project-files/final-package/Thesis_code_and_results.zip)
- **[DATA]** Two different seed-42 char-CNN runs exist: the teammate's Kaggle GPU run and Claude's CPU run. Their paraphrase macro-F1 per fold differs by up to 0.062 (Grok 0.590 vs 0.529; ChatGPT 0.488 vs 0.564), although the 5-fold means are equal (0.535). trackb_results_v4.csv uses the CPU run. — [results_v4_proposed_cnn.csv](/mnt/project-files/trackb-v4/bert-kaggle/results_v4_proposed_cnn.csv), [results_v4_proposed_cnn_42.csv](/mnt/project-files/trackb-v4/cnn-local/results_v4_proposed_cnn_42.csv)
- **[DATA]** Different baselines are used for the "hard cases help BanglaBERT" message:
  - Track B: A (own loop) 0.620 → B 0.728 (3 seeds).
  - HardCases notebook: Track A BanglaBERT full 0.659 → +hard 0.748 → +hard+HN 0.797 (seed 42).

  — [trackb_results_v4.csv](/mnt/project-files/trackb-v4/trackb_results_v4.csv), [summary_seed42_all_folds.csv](/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/summary_seed42_all_folds.csv)

### Inferences
- The 3-seed BanglaBERT and CNN results are robust within their own family.
- All "all model types + hard cases + HN" claims, the ablation claims (BanglaT5 ≥ Gemini, more pairs is better) and the two-sided and external tests rest on 1 seed.
- The CNN run-to-run spread (±0.06 per fold) means that single-seed per-fold differences of about 0.05 are not meaningful.

### Gaps
- None beyond those noted.

## 7. Two-sided test (AI-polished humans)

### Takeaway
The 200 humans are raw merge_dataset_V2_1 human rows, cut to at most about 350 characters (mean 230 characters, about 35 words). 148 of them had been removed from v4 for being under 50 words, so they are shorter than any training text. None overlaps the training data. But the models were trained on all `main` data, Gemini, ChatGPT and DeepSeek included, with gemini_para hard cases. So this is not an unseen-generator test, and it rests on one seed.

### Cited Findings
- **[DATA]** test_texts.csv has 1,142 texts:

  | Type | Count |
  |---|---|
  | human original | 200 |
  | polished by Gemini | 200 |
  | polished by DeepSeek | 200 |
  | paraphrased by Gemini | 200 |
  | paraphrased by DeepSeek | 142 |
  | ChatGPT paraphrase (dataset) | 200 |

  Human originals: 70–348 characters, 12–61 words, mean 35 words. The file is in the final package only; it is not in limitations/two_sided/. — [package: 3_Q3…/g_two_sided…/data/test_texts.csv](/mnt/project-files/final-package/Thesis_code_and_results.zip)
- **[DATA]** All 200 human originals match raw rows of merge_dataset_V2_1.csv in all_datasets_merged_20601.csv. 148 were removed from v4 for having fewer than 50 words; about 52–53 are in the v4 paraphrase subset. 18 of them are also hard-case sources (paraphrase-subset sources, never used in training). They are identical to the cross-rewriter `all_texts_300.csv` texts. That file's `pair_id` is not a v4 raw_id: 296 of 300 point to unrelated main AI rows. — recomputed; [all_texts_300.csv](/mnt/project-files/trackb-v4/cross-rewriter/all_texts_300.csv)
- **[CODE]+[DATA]** run_ts.py:
  - Training = `main` rows with cosine below 0.8 to the paraphrase set and below 0.5 to the test texts. The log shows "train 12180 dropped 0".
  - Validation = random 10% of rows (not by cluster).
  - Hard cases = 2,005 pairs (main sources in train, gemini_para included).
  - HN = 2,005 snippets.
  - Seed 42; models LR, SVM, RF and CNN.
  - bb_ts.py scores the Track A `model_lime` (Grok-4 Fast fold BanglaBERT full, seed 42), which was trained with Gemini, ChatGPT and DeepSeek texts.

  — [run_ts.py](/mnt/project-files/trackb-v4/limitations/two_sided/run_ts.py), [ts.log](/mnt/project-files/trackb-v4/limitations/two_sided/ts.log), [bb_ts.py](/mnt/project-files/trackb-v4/limitations/two_sided/bb_ts.py)
- **[DATA]** Results: AUC for polished vs human is 0.47–0.53 for every model. Share flagged as AI on human originals: 13–66% depending on model; for example CNN plain 48%, Track A BanglaBERT 34%. — [two_sided_auc.csv](/mnt/project-files/trackb-v4/limitations/two_sided/two_sided_auc.csv), [two_sided_table.csv](/mnt/project-files/trackb-v4/limitations/two_sided/two_sided_table.csv)

### Inferences
- The high false-alarm rates on the human originals are partly an out-of-distribution length effect: all test texts are about 35 words, below the 50-word training minimum.
- The "paraphrased by Gemini/DeepSeek" rows were scored by models that saw those generators in training.
- Only 142 of the 200 DeepSeek paraphrases exist.

### Gaps
- No script in the project builds two_sided_table.csv or two_sided_auc.csv from scores.csv.
- The prompts and settings for polishing and paraphrasing are not documented in this folder.

## 8. What was not done, is missing, or cannot be rerun

### Takeaway
The core splits and predictions are complete and reproducible. Several analysis outputs, however, depend on files that exist only in a scratchpad, or on code that is missing. No fold-level model weights were saved, and several components cannot be rerun at all.

### Cited Findings
- **[CODE]** No fold models were saved. Track A uses `save_strategy='no'` and saves only `model_lime` (Grok-4 Fast fold, BanglaBERT full, seed 42), which is in model_lime-…zip. Track B saves no fold models. The `final` B model (`trackb_B_final`) is not in the project files. — [Track A cell 21–22](/mnt/project-files/track-a-v4/BanglaRAiDAR_trackA_v4.ipynb); [model_lime zip](/mnt/project-files/model_lime-20261130T204750Z-1-001.zip)
- **[CODE]** Hidden dependencies on a scratchpad:
  - sig.py, sig2.py and crit.py load the classical hard-case predictions from `…/scratchpad/hc/cls/state_v4_hardcases.pkl` and HN pkls from `…/scratchpad/proof/`.
  - big_tests.py and extra_checks.py load `…/scratchpad/final_kaggle/data/state.pkl` and `trackA_pred_v4.pkl`.
  - The classical hard-case prediction pickle is in neither /mnt/project-files nor the final package; the package has only the CSV results. Track A pred_v4.pkl is in project files but not in the package.

  — [sig.py](/mnt/project-files/trackb-v4/limitations/sig.py), [crit.py](/mnt/project-files/trackb-v4/limitations/crit.py), package listing
- **[DATA]** Outputs with no producing script:
  - matched_fpr_cnn.csv
  - false_alarm_analysis.txt (including the "middle model" average)
  - two_sided_table.csv and two_sided_auc.csv
  - raidar_on_v4_check.txt (only text)

  — /mnt/project-files/trackb-v4/cnn-local/, /mnt/project-files/trackb-v4/limitations/
- **[STATED]+[DATA]** External test: the Rupa & Roy xlsx was removed by its authors. Only scores are kept, with no text, so it cannot be rerun. The log shows the hard-case CNN gets worse externally (F1 0.560 → 0.539; false alarms 0.271 → 0.659), one seed. — [ext_42.log](/mnt/project-files/trackb-v4/cnn-local/ext_42.log), [WHERE_IS_WHAT.md](/mnt/project-files/WHERE_IS_WHAT.md)
- **[CODE]** Things that were not done (none found in the audited code):
  - A validation-threshold operating point on the paraphrase set.
  - Human evaluation or annotation of the paraphrase labels; this matters given that 15 AI rewrites have pair_sim ≥ 0.99.
  - Multiple seeds for the extra encoders, the masked runs, the hard cases on the top models, or the ablations.
  - Different fold-split seeds: the folds are fixed by SEED = 42, so split variance is not measured.

  — scripts listed above
- **[CODE]** Rerun gaps:
  - The README's command-line instructions (`IN=… OUT=… python v4_trackb_run.py cnn 0 42`) fail unless augmap.b64 is first copied into OUT: the script reads `{OUT}/augmap.b64`, and trackb_v4_inputs.zip does not include it. The Kaggle notebook does write it.
  - The .sh files hard-code scratchpad paths.
  - augA.py needs a Gemini API key.

  — [v4_trackb_run.py](/mnt/project-files/trackb-v4/kaggle/v4_trackb_run.py); [trackb_v4_kaggle.ipynb cell 3](/mnt/project-files/trackb-v4/kaggle/trackb_v4_kaggle.ipynb)

### Inferences
- sig, crit and big_tests cannot be fully rerun from the final package, so their significance and threshold results for the classical models are unreproducible from the delivered files.

### Gaps
- I did not open the .docx notes or the LaTeX, so whether the report states these limitations was not checked.

## 9. WHERE_IS_WHAT.md and the final package README vs reality

### Takeaway
Most numbers in the package README match the CSVs, but several statements are outdated or too strong: the "★" notes version, the v3 row count, "every Q3 script checks folds", "every main gain is significant", and the 15.8% "best Track A" basis. The package also lacks files the scripts need.

### Cited Findings
- **[DATA]** WHERE_IS_WHAT.md errors:
  - It stars `Thesis_full_notes_v7.docx` as "the ONE full study-notes doc", but v8 (7 Dec 09:56) exists and is the one in the package.
  - It calls `bangla_clean_14,150.csv` the old v3 data; the file has 14,133 rows.
  - It says Kaggle notebook `notebookee18691dd5` ran "BanglaBERT A/B/D + CNN, 5 folds × 3 seeds". The teammate's CNN in bert-kaggle is seed 42 only, and the 3-seed CNN numbers come from Claude's CPU runs in cnn-local.

  — [WHERE_IS_WHAT.md](/mnt/project-files/WHERE_IS_WHAT.md); /mnt/project-files/trackb-v4/
- **[DATA]** Package README claims that hold: c) .541 → .639, false alarms 27% → 47%; e) .655, AUC .715, false alarms 36%; b) .620 → .728 and D .734; f) SVM .579 → .674 → .686, RF false alarms 37% → 55% → 19%, BanglaBERT full .659 → .748 → .797, LoRA .411 → .783 → .813. — [trackb_results_v4.csv](/mnt/project-files/trackb-v4/trackb_results_v4.csv), [comparison_classical.csv](/mnt/project-files/trackb-v4/hardcases-colab/results/comparison_classical.csv), [summary_seed42_all_folds.csv](/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/summary_seed42_all_folds.csv)
- **[DATA]** Package README claims that are off:
  - "13 models, 137 runs": 137 counts only the transformer runs; the total is 187 test runs.
  - "paraphrase only .39–.66": the per-model range is .41–.66 excluding @512 and .41–.69 including it; per-run values go from .34 to .74.
  - "Every Q3 script checks that its fold sizes equal Track A's": v4_proposed.py (the BanglaBERT results), run_ts.py and the ext job have no such check. The check is sizes only and cannot detect the normaliser.
  - "Every main gain is significant (p < .001)": false for hard → HN F1 on LR, RF and NB, and for B → D.
  - "hardcase_pairs_all.csv … 2,576 hard-case pairs": the file has 2,600 rows, 2,576 of them ok, and 2,570 are used.

  — package README (in the zip); [results_v4.csv](/mnt/project-files/track-a-v4/results/results_v4.csv); [significance_paired_bootstrap.csv](/mnt/project-files/trackb-v4/limitations/significance_paired_bootstrap.csv)
- **[DATA]** Package contents: 196 entries. It includes bangla_clean_v4.csv, hardcase_pairs_all.csv, augmap.b64, hardcases_v4.csv, both notebooks, Track B scripts, the HN pkls for 3 seeds and the two-sided test_texts.csv. It does not include:
  - Track A pred_v4.pkl
  - the classical hard-case prediction pickle
  - model_lime weights (needed by bb_ts.py and bb_ext.py)
  - the raw 20,601-row CSV (needed by the build notebook)
  - code for matched_fpr, false_alarm_analysis and the two-sided tables

  — [Thesis_code_and_results.zip](/mnt/project-files/final-package/Thesis_code_and_results.zip)
- **[DATA]** trackb_results_v4.csv is byte-identical in trackb-v4/ and cnn-local/. kaggle/v4_trackb_run.py is identical to the cnn-local copy and to the package copy. — cmp/diff

### Inferences
- A reader rebuilding from the package alone can rerun the dataset build only if they have the raw CSV. They can rerun Track A, Track B and the HardCases notebook. They cannot rerun the significance and threshold checks for the classical models, or the two-sided BanglaBERT scores.

### Gaps
- Kaggle notebooks and datasets in the teammate's account, and the Google Drive folders, could not be checked.
