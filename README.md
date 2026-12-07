# Paraphrase-Robust Detection of AI-Generated Bangla Text: code and results

This folder holds only the work that is kept in the thesis.

**The one strong claim (chosen 7 Dec 2026):** training with paraphrase hard cases plus short human hard negatives raised paraphrase-set macro-F1 **and** AUC over the plain detector for all 10 model types, in all 60 held-out-generator fold runs, every gain significant (transformers and classical: seed 42 vs Track A seed 42; CNN: 3 seeds; 5 folds). Evidence: `7_final_audit/`.

It follows the story in three questions:

- **Q1.** Do existing detectors catch AI text from an AI they never saw, and AI text that was paraphrased? (Track A)
- **Q2.** Does rewriting (RAiDAR) solve the paraphrase problem? (rewriting study + cross-rewriter test)
- **Q3.** Do hard cases fix it, and do hard negatives fix the false alarms that hard cases cause? (proposed method)

All runs use the v4 dataset and the same 5 leave-one-generator-out folds as Track A: Gemini, ChatGPT, DeepSeek, Grok-4 Fast and Others. The Q3 fold scripts (CNN, ablation, hard cases on all model types) check that fold sizes equal Track A's and stop if they don't; the teammate's `v4_proposed.py`, the two-sided test and the external job do not. The final audit rebuilt the folds and matched every saved prediction file to Track A row by row (0 mismatches). Paraphrase numbers are means over all 5 folds, the same basis as Track A's `table4_paraphrase.csv`. The paraphrase set was made by ChatGPT, which is a training AI in 4 of the 5 folds; the ChatGPT fold alone is the fully unseen case. Always say which seed basis a number uses (seed 42 or 3-seed mean).

## Folder map

| Folder | What it is | Code by | Run by | Key result |
|---|---|---|---|---|
| `0_data` | `bangla_clean_v4.csv` (the dataset, `subset` main / paraphrase), `hardcase_pairs_all.csv` + `augmap.b64` (2,600 rows, 2,576 marked ok, and their map to v4 rows), `hardcases_v4.csv` (2,570 pairs already mapped) | — | — | — |
| `1_Q1_trackA_benchmark` | Dataset build notebook, Track A notebook (13 models; 137 transformer + 50 classical = 187 runs), all result tables and figures, `pred_v4.pkl` (saved predictions) | Claude | Samira (Colab) | Normal test .93–.99 macro-F1; paraphrase only .41–.66 (3-seed mean; BanglaBERT full .659) |
| `2_Q2_rewriting_RAiDAR/a_rewriting_study_teammate` | `partC.py` = rewriting on the 14,133-text set (RQ1–RQ3, needs `common_new.py`); `paired1000_gemini_kaggle.ipynb` = Exp A; `ctrl_code.py` = Exp C; `ext_code.py` = Exp B; `rq1fix.py` = 15 rewrite features + LR (one line) | Teammate | Teammate (Kaggle) | Rewrite distance AUC .553 overall, works only on the Gemini fold (.73) |
| `2_Q2_rewriting_RAiDAR/b_cross_rewriter_2AI_final` | 200 human texts; Gemini and DeepSeek paraphrase them, then each "fixes" human, own and other AI text (142 usable topics) | Claude (analysis) | Mumtahin (free chats) | DeepSeek changes its own text least (0.4% vs 1.7%, p<.001); Gemini same direction but not confirmed (p=.28) |
| `2_Q2_rewriting_RAiDAR/c_cross_rewriter_3AI_final` | Same test with ChatGPT added: 300 topics, each of 3 AIs paraphrases, then each AI "fixes" every version. `self_recognition_normalised.py` divides edits on AI text by edits on human text | Claude (analysis) | Mumtahin (free chats) | DeepSeek recognises its own text (0.27 vs 0.80 and 0.45, ranges above zero); Gemini does not; every AI edits ChatGPT text least |
| `3_Q3.../a_hard_case_set_builder_teammate` | `augA.py`: builds the hard-case pairs (BanglaT5, back-translation, Gemini) | Teammate | Teammate | 2,576 ok pairs (2,570 used on v4) |
| `3_Q3.../b_banglabert_A_B_D_teammate_kaggle` | BanglaBERT A (plain), B (+hard cases), D (+contrastive), 5 folds × 3 seeds | Teammate | Teammate (Kaggle) | Paraphrase F1 A .620 → B .728 (main result); D .734 (no real gain over B) |
| `3_Q3.../c_charCNN_plain_vs_hard_3seeds_claude` | 1 MB char-CNN, plain and + hard cases, 3 seeds | Claude | Claude (CPU) | .541 → .639, but false alarms 27% → 47% |
| `3_Q3.../d_ablation_which_paraphraser_how_many_claude` | Which paraphraser (BanglaT5 / back-translation / Gemini / mixed, 354 each), how many (25/50/100%), grapheme CNN | Claude | Claude (CPU) | Free BanglaT5 ≥ paid Gemini; more pairs, better |
| `3_Q3.../e_charCNN_hard_negatives_3seeds_claude` | CNN + hard cases + hard negatives (short human snippets), 3 seeds | Claude | Claude (CPU) | .655, AUC .715, false alarms 47% → 36% (plain CNN: 27%) |
| `3_Q3.../f_hard_cases_on_all_model_types` | The same recipe on LR / NB / SVM / RF (CPU) and on the top 5 transformers (Kaggle notebook) | Claude | Claude (classical, CPU), Samira (Kaggle GPU: 5 transformers × 2 conditions × 5 folds, `results/kaggle/`) | SVM .579 → .674 → .686; RF false alarms 37% → 55% → 19%. BanglaBERT full .659 → .748 → .797 with false alarms 29% → 43% → 24%; BanglaBERT LoRA .411 → .783 → .813 (false alarms 31% → 21%) |
| `3_Q3.../g_two_sided_test_AI_polished_human` | Human texts lightly polished by Gemini / DeepSeek versus paraphrased: how often is each flagged as AI? | Claude | Claude (CPU) | AI-polished human text is not flagged (AUC ≈ .50 for every detector); hard negatives cut false alarms on the new texts too |
| `3_Q3.../h_external_test_limitation` | Rupa & Roy texts, scores only (texts removed). Report only with the supervisor's OK: the authors removed the data from Mendeley | Claude | Claude (CPU) | Hard-case gain does not transfer (limitation) |
| `3_Q3.../code_shared` | Main scripts for b–e and h, plus the one-click Kaggle notebook | Teammate (base) + Claude | — | — |
| `4_summary_tables` | `trackb_results_v4.csv` (every model, fold and seed), summary text, the same-false-alarm (5% FPR) table, the false-alarm analysis | — | — | At 5% false alarms (oracle threshold picked on the test humans, so an upper bound): CNN + hard cases 20.8% (3 seeds) vs best Track A 15.8% (3-seed mean, 256 tokens) |
| `5_doc` | `Thesis_FINAL_notes_v9.docx` (the one explanation doc, final) + `build9.py` / `charts9.py` | Claude | — | — |
| `6_limitation_checks` | Paired significance tests (all models vs Track A), threshold check, short-text recall, usage rules, cross-rewriter confidence ranges, RAiDAR re-check on v4, the two-sided test | Claude | Claude (CPU, on saved predictions) | Plain → recipe gains in F1 and AUC significant on all 10 models. NOT significant: hard negatives on top of hard cases for LR (p = .056) and RF (p = .60) F1; NB F1 gets worse; LoRA false-alarm rise under hard cases. B → D p = .008 but AUC falls. Doc sections 5.4–5.7 |
| `7_final_audit` | Final audit (7 Dec): data, splits, code, every claim's strength, literature check, the one strong claim | Claude | — | Leak-free; lead claim holds on 10/10 models, 60/60 folds |

## How to rerun

- **Track A:** open `1_Q1_trackA_benchmark/code/BanglaRAiDAR_trackA_v4.ipynb` in Colab with `bangla_clean_v4.csv`.
- **BanglaBERT A/B/D + CNN:** import `code_shared/trackb_v4_kaggle.ipynb` into Kaggle. Add the two CSVs from `0_data` as input, choose GPU T4 x2, and Save & Run All (about 4 h).
- **CNN only (CPU is enough):**
  ```
  pip install torch pandas scikit-learn regex emoji git+https://github.com/csebuetnlp/normalizer
  IN=<folder with the CSVs> OUT=<out> python v4_trackb_run.py cnn 0 42
  ```
  Copy `augmap.b64` from `0_data` into OUT before the first run.
  For the ablation and hard negatives: `SEEDA=42 IN=... OUT=... python v4_cnn_ablation.py abl 0 HN` (or `S_bt5,S_bt,S_gem,S_mix`, or `F25,F50,G0,G1`).
- **All model types + hard cases:** import `f_.../code/HardCases_TopModels_kaggle.ipynb` into Kaggle with the `0_data` files plus Track A's `results_v4.csv`.
- **Cross-rewriter:** `python analyse_round2.py CrossRewriter_filled_200.xlsx all_texts_200.csv`
- The analysis scripts in `6_limitation_checks` (sig.py, sig2.py, crit.py) and `f_.../results/kaggle` (big_tests.py, extra_checks.py) now use paths inside this package; run them from anywhere. The `.sh` files, `classical_cpu_run_claude.py` and the two-sided scripts still contain Claude's own folder paths: change them to your own.
- Not included: fold model weights (never saved), the Track A demo model `model_lime`, and the raw 20,601-row CSV (in Samira's Drive) needed by the build notebook. The outside test (h) has scores only: its data was withdrawn by the authors.
- Expect results within small seed noise (about ±.01 for the CNN), not bit-identical. GPU and CPU differ in thread order.

## Not included (tried, cut from the story)

v3 experiments on the old 14,133 dataset (teacher model, fusion/cascade, kNN memory, k-shot, epoch study, attacks); the rewrite pilots with Qwen, Gemma and OpenRouter; the conference-paper notebooks (LoRA vs full on the paired 1,000-pair set); old explainer docs v2–v6. They are all still in Samira's Drive, in the folder "All code" (01–18). The demo website code is in the GitHub repo Sum0507/Demo_app_thesis.

No API keys are in this package. Kaggle scripts read keys from Kaggle Secrets.
