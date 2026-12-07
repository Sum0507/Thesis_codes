# Cross-rewriter: does "own < other AI < human" hold for every rewriter? (coordinator check, 2026-12-07)
Source: /mnt/project-files/trackb-v4/cross-rewriter/results/distances_3ai.csv; 219 topics (213 for ChatGPT rows) where no AI copied (all copy_* False). Grapheme Levenshtein % changed, mean; paired Wilcoxon on non-zero diffs.
| Rewriter | human | Gemini text | DeepSeek text | ChatGPT text |
|---|---|---|---|---|
| Gemini | 2.91 | 2.76 (own) | 2.48 | 1.23 |
| DeepSeek | 2.07 | 1.63 | 0.54 (own) | 0.23 |
| ChatGPT | 7.87 | 4.19 | 3.51 | 1.32 (own) |
- AI text < human: holds for all rewriters (p<.001) except DeepSeek on Gemini text (p=.31).
- Own least: Gemini NO (own > DS text p=.14 ns; own > ChatGPT text p<1e-11); DeepSeek partial (own<human p<1e-16, own<Gemini p<1e-11, but ChatGPT text < own p=.007); ChatGPT YES full order (all p<1e-9) but confounded: all rewriters edit ChatGPT text least (polish).
- Fair writer-wise normalised test (self_recognition_normalised.csv): only DeepSeek clear (.27 vs .80/.45, CIs >0); Gemini no (.98 vs .86/.56); ChatGPT mixed (.19 vs Gemini .43 CI>0, but DeepSeek .12).
- Verdict: "AI < human" generalises; "own least" does not generalise; edit amount tracks polish/source. Not tested on other domains/lengths (one set of ~350-char texts, free chats, 1 run).
