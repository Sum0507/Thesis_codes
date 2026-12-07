# Novelty audit: "Paraphrase-Robust Detection of AI-Generated Bangla Text" against the 2023-2026 literature

Scope: closest prior work for each of the 6 thesis contributions, with verdicts (NEW / NEW FOR BANGLA ONLY / NOT NEW, must cite), checks on the cited arXiv IDs, and a proposed novelty sentence. Searches ran on 2026-12-07. arXiv rate-limited some fetches near the end; those items are marked.

## Q1. Verification of the cited IDs and titles (corrections included)

### Takeaway
All six arXiv IDs in the brief exist and match their claimed topics. Four details need correcting: Learning2Rewrite (L2R) is in ACL 2025 main track; DAMAGE appeared at the GenAIDetect 2025 workshop; Tasnim & Khondoker (2026) is apparently not a Bangla paper; Shill & Nandi is English-only and trains nothing.

### Cited Findings
- **RADAR**: Hu, Chen, Ho. "RADAR: Robust AI-Text Detection via Adversarial Learning." arXiv 2307.03838 (v2, Oct 2023), NeurIPS 2023. It trains a paraphraser and a detector against each other on 8 LLMs and 4 datasets. The abstract names "false accusations of innocent writers" as a motivation, but the abstract reports no FPR results on human text. — [arXiv](https://arxiv.org/abs/2307.03838); venue per [Consensus record](https://consensus.app/papers/details/w:27f5bc57-cdc5-4b38-9d80-2aab5c4ec395/?utm_source=claude_desktop)
- **Pangram**: Emi & Spero. "Technical Report on the Pangram AI-Generated Text Classifier." arXiv 2402.14873 (v1 Feb 2024, v3 Jul 2024). Hard negative mining with synthetic mirrors gives "orders of magnitude lower false positive rates." — [arXiv](https://arxiv.org/abs/2402.14873)
- **L2R**: Li, Hao, Zhao, Yang, Mao. "Learning to Rewrite: Generalized LLM-Generated Text Detection." arXiv 2408.04237. **Correction:** the arXiv page lists no venue, but the camera-ready is ACL 2025 (Vol. 1: Long Papers), pp. 6421-6434. — [arXiv](https://arxiv.org/abs/2408.04237); [ACL PDF](https://www.cs.columbia.edu/~junfeng/papers/learn2rewrite-acl25.pdf)
- **ARB**: Perrone & Romano. "ARB: A Matched Authorship-Rewriting Benchmark Dataset for AI-Text Detector Evaluation." arXiv 2607.29539, 31 Jul 2026. It is a benchmark, not a detection method. — [arXiv](https://arxiv.org/abs/2607.29539)
- **Islam et al.**: Islam, Samu, Hossain, Zaman, Bhuiyan. "Detecting AI-Generated Paraphrases in Bengali: A Comparative Study of Zero-Shot and Fine-Tuned Transformers." arXiv 2512.21709, 25 Dec 2025, accepted at ICCIT 2025. — [arXiv](https://arxiv.org/abs/2512.21709)
- **Shill & Nandi**: "Attacking Only Half the Data: Two-Sided Evaluation of AI-Text Detector Robustness." arXiv 2610.18151, 13 Oct 2026. The title and claim are confirmed (details in Q3). — [arXiv](https://arxiv.org/abs/2610.18151)
- **RAiDAR**: Mao, Vondrick, Wang, Yang. "Raidar: geneRative AI Detection viA Rewriting." arXiv 2401.12970, ICLR 2024. — [arXiv PDF](https://arxiv.org/pdf/2401.12970)
- **Panickssery et al.**: Panickssery, Bowman, Feng. "LLM Evaluators Recognize and Favor Their Own Generations." arXiv 2404.13076, NeurIPS 2024 (oral). — [arXiv](https://arxiv.org/abs/2404.13076v1); [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2024/hash/7f1f0218e45f5414c79c0679633e47bc-Abstract-Conference.html)
- **DAMAGE**: Masrour, Emi, Spero (Pangram Labs). "DAMAGE: Detecting Adversarially Modified AI Generated Text." arXiv 2501.03437 (Jan 2025), published at the GenAIDetect 2025 workshop. — [arXiv](https://arxiv.org/pdf/2501.03437); [ACL Anthology](https://aclanthology.org/2025.genaidetect-1.9.pdf)
- **Rupa & Roy**: "A benchmark dataset for detecting AI-rewritten Bengali text from authentic human-written sources." *Data in Brief* 69 (2026) 113424, doi:10.1016/j.dib.2026.113424. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13814502)
- **Tasnim & Khondoker**: S. Tasnim & A. Z. Khondoker (2026). "Robust Detection of AI-Generated Text Using Stylometric-Semantic Modeling Under Paraphrasing and Adversarial Rewriting." IEEE QPAIN 2026, pp. 1-6. It uses the public "Human vs. LLM Text Corpus." The abstract does not say the data is Bangla, so it appears to be English. Reported results: "TF-IDF baseline outperformed embedding-based approaches with an accuracy of 83.14%" and a hybrid LightGBM model lost "just a 2.52% loss in F1-score after paraphrase attacks." No FPR analysis is reported. — [BRAC repository](https://dspace.bracu.ac.bd/items/14fd7e87-9e13-42e5-accf-350a65c5768b)
- **DeTeCtive**: Guo et al. "DeTeCtive: Detecting AI-generated Text via Multi-Level Contrastive Learning." NeurIPS 2024, arXiv 2410.20964. Existence and venue are confirmed; the full text was not read. — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a117a3cd54b7affad04618c77c2fb18b-Abstract.html)
- **DIPPER**: Krishna et al. "Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense." NeurIPS 2023, arXiv 2303.13408. The DIPPER paraphraser "drops detection accuracy of DetectGPT from 70.3% to 4.6% (at a constant false positive rate of 1%)." Their retrieval defense catches 80-97% of paraphrases "while only classifying 1% of human-written sequences as AI-generated." — [Consensus record](https://consensus.app/papers/details/w:10b2a38b-9d45-430f-8962-43597e6a535c/?utm_source=claude_desktop); [arXiv](https://arxiv.org/pdf/2303.13408)
- **OUTFOX**: Koike et al. AAAI 2024. The detector uses adversarially generated essays as in-context examples and gains up to +41.3 F1 on attacker texts. It is evaluated on student essays (English). — [Consensus record](https://consensus.app/papers/details/w:386ac29f-28cc-4b66-ae2a-9d50b44d091b/?utm_source=claude_desktop)

### Inferences
- Use the corrected venues in the thesis bibliography: L2R in ACL 2025, RADAR in NeurIPS 2023, DAMAGE at GenAIDetect 2025, Panickssery et al. in NeurIPS 2024.
- Do not cite Tasnim & Khondoker 2026 as a Bangla work unless the full text shows Bangla data.

### Gaps
- Not re-read this session: Liang et al. 2023, "GPT detectors are biased against non-native English writers" (arXiv 2304.02819, published in *Patterns* 2023). Bibliographic details are from memory and should be checked before citing.
- Not re-read this session: M4 (EACL 2024), M4GT-Bench (ACL 2024) and SemEval-2024 Task 8. Their exact claims should be checked from the original papers.

## Q2. Contribution 1: leak-free Bangla benchmark (13 detectors, leave-one-generator-out, near-duplicate clustering, paraphrase test set)

### Takeaway
**Verdict: NEW FOR BANGLA ONLY.** Leave-one-generator-out evaluation, grouped splits that prevent leakage, and the finding "robust to unseen generators but not to paraphrase" are all established in English and multilingual work. Two 2026 Bangla resources already use leave-one-generator-out and source-grouped splits: BanglaMGT-Bench (under review) and the MahatirTusher Hugging Face (HF) model card. What stays new is the combination, in Bangla, of the scale (10+ current commercial generators, 13 detectors), near-duplicate clustering, and a paired paraphrase test set showing the gap (.93-.99 vs .39-.66 F1).

### Cited Findings
- **BanglaMGT-Bench** (Jenny, Hossain, Patwary, Hui, Islam; "Script Matters: Robust Detection of Machine-Generated Text in Bangla Online Content Across Native, Romanized and Code-Mixed Scripts"; manuscript under review, 2026; no arXiv ID found).
  - Generators: gpt-oss-120b, Mistral Small, Llama-3.1-8B, Claude Haiku 4.5, Gemini 2.5 Flash(-Lite).
  - Leakage control: "a human source document, its topic-matched machine texts, and their attacked variants stay in the same partition."
  - The repo lists a leave-one-generator-out analysis.
  - Attacks: 1,794 paraphrased machine texts, plus back-translation, code-mixing and transliteration attacks.
  - Reports TPR at 1% FPR and warns that detectors err on "short, informal, and romanized human writing."
  - No headline numbers are public. — [GitHub](https://github.com/MIHMahmudEli/banglamgt)
- **MahatirTusher/bangla-ai-text-detector** (HF model card, 2026): BanglaBERT with supervised contrastive training and temperature scaling.
  - Generators: GPT-5.6 Luna, Claude Sonnet 4, DeepSeek-V4, Gemini 3.1 Pro, Grok 4.1.
  - Reports "Cross-generator unseen-AI recall: 95.04%" under leave-one-generator-out validation, and human specificity of 95.99%.
  - No paraphrase robustness is reported. — [Hugging Face](https://huggingface.co/MahatirTusher/bangla-ai-text-detector)
- **Islam et al. (ICCIT 2025)** fine-tuned XLM-R, mDeBERTa, BanglaBERT, IndicBERT and mBERT to detect "AI-generated paraphrases" in Bengali.
  - Zero-shot accuracy is near chance (~50%); fine-tuned models reach about 91% accuracy/F1; IndicBERT is weaker.
  - The abstract names no generators and has no FPR analysis. — [arXiv 2512.21709](https://arxiv.org/abs/2512.21709)
- **Rupa & Roy (2026)**: 4,008 Bengali texts in 2,004 human/AI-rewritten pairs.
  - Rewriters: ChatGPT 548, DeepSeek 805, Gemini 343, Claude 308.
  - Domains: literature, education, news. Average lengths: AI 63.1 words, human 58.3.
  - The only baseline is length-only logistic regression (AUC 0.598). No trained detectors, paraphrase experiments or FPR analysis. — [Data in Brief / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13814502)
- **BanglaAiDetect** (S. M. Hossain, BUET; Zenodo, 29 Sep 2025): 40,000 texts (20k human, 20k AI) from Gemini 2.5 Pro (via BanSum), GPT-4 and Grok-4. Files are embargoed until 30 Dec 2026. No paraphrase or FPR analysis. — [Zenodo](https://zenodo.org/records/17225481)
- **BanglaDetect** (GitHub shaon5775; "Genre-Fair Evaluation of Zero-Shot Machine-Generated Text Detection in Bangla, and a Label-Free Multi-Signal Detector"; under submission).
  - Genre-matched test set G2: 611 human + 611 AI texts.
  - Paraphrase test W uses a Llama-3.1-8B-Instruct paraphraser. Test W2 truncates human texts to the paraphrase length distribution.
  - Reports TPR at 1%/5% false-alarm rates. No paraphrase training. — [GitHub](https://github.com/shaon5775/BanglaDetect)
- **BanglaLorica** (arXiv 2601.04534) works on watermarking for Bangla generation, not post-hoc detection. — [arXiv](https://arxiv.org/html/2601.04534v1)
- **English and multilingual precedent** for "unseen generators fine, paraphrase not":
  - RAID: over 6M generations, 11 models, 11 attacks; finds detectors "easily fooled by adversarial attacks... and unseen generative models." — [RAID, ACL 2024](https://consensus.app/papers/details/w:e59ff6f6-d39d-4153-9d07-bce2a70ca6bb/?utm_source=claude_desktop)
  - DetectRL-X (8 languages, no Bengali): neural detectors' binary F1 drops by 28.1% in its cross-paraphrase setting; "detection performance correlates positively with text length." — [arXiv 2605.15518](https://arxiv.org/pdf/2605.15518)
  - IndicDetect covers Hindi, Telugu and Tamil only (Bengali excluded, "precluded by the absence of large-scale, domain-balanced corpora"). Back-translation attack only, minimum 400 tokens. — [arXiv 2608.29919](https://arxiv.org/pdf/2608.29919)

### Inferences
- Leave-one-generator-out and grouping by source are not novel even within Bangla (BanglaMGT-Bench, MahatirTusher). The thesis should claim the specific package, not the protocol:
  - near-duplicate clustering;
  - more current commercial generators (Kimi, GLM, Qwen, Copilot are absent from the Bangla resources found);
  - 13 detectors;
  - the measured paraphrase gap.
- The thesis's unseen-generator F1 of .93-.99 is in line with MahatirTusher's 95% leave-one-generator-out recall, which supports its plausibility.
- Islam et al.'s ~91% on "AI paraphrases" seems to contrast with the thesis's .39-.66. The likely reason is that Islam et al. train and test on the same paraphrase distribution, whereas the thesis tests paraphrase as a held-out shift. The thesis should explain this difference.

### Gaps
- Islam et al.'s data construction (which LLM paraphrased, split design) could not be checked: arXiv HTML was rate-limited twice.
- BanglaMGT-Bench and BanglaDetect have no public numbers or preprint, so overlap in results cannot be judged.

## Q3. Contribution 3: hard-case training raises false alarms on short human text; one-sided evaluation hides it

### Takeaway
**Verdict: NOT NEW as a phenomenon (must cite DAMAGE and Shill & Nandi). NEW FOR BANGLA, and new in breadth: it is measured across 10 detector families, focuses on short text, and comes from training on paraphrase augmentation.**
- DAMAGE (2025) already reports that adding humanized/paraphrased AI text to training "significantly compromised" precision.
- Shill & Nandi (2026) argue that evaluating attacks on AI text alone ("one-sided") hides false accusations, and that these concentrate in short texts.
- Neither does what the thesis does: train with paraphrase hard cases and then measure the rise in short-text false alarms across model families.

### Cited Findings
- **DAMAGE**, the closest prior work:
  - When the authors trained on all humanizers, "our precision (i.e. false positive rate) is significantly compromised" (Sec. 5.4).
  - Table 8: the all-humanizer model has 6.00% FPR at threshold 0.5, versus 3.47% for the final model. Their fix was to restrict augmentation to high-fluency humanizers and add humanized human text (see Q4).
  - Setting: English, ~300-word chunks, 512-token window. — [arXiv 2501.03437](https://arxiv.org/pdf/2501.03437); [GenAIDetect 2025](https://aclanthology.org/2025.genaidetect-1.9.pdf)
- **Shill & Nandi (arXiv 2610.18151, Oct 2026)**:
  - They argue prior robustness tests attack only machine text, although human text is also routinely edited (grammar correction, formatting, invisible characters).
  - Under two-sided attacks across RAID and DetectRL with 9 detectors, "39 detector-attack pairs show significantly worse AUROC two-sided, and none shows a significant gain." Attacked human text is misclassified at rates up to 100%.
  - On length: false accusations "concentrate" in short texts. RADAR "flags 61% of 50-word human texts."
  - Limits: English only ("Our corpora are English-only"). No training or augmentation: off-the-shelf detectors only. No hard negatives proposed. — [arXiv HTML](https://arxiv.org/html/2610.18151)
- **Kazakh study** (Ozaman, Nazarbayev Univ., arXiv 2610.15870, 2026), a low-resource precedent for the short-text FPR mechanism:
  - Fine-tuned mDeBERTa flags 24.4% of 50-word human passages vs 7.6% at full length.
  - Attributed to training data in which "machine outputs are shorter... so brevity looks like evidence of machine authorship." — [arXiv](https://arxiv.org/html/2610.15870)
- **Janga & Zhan** ("How Short Is Too Short? Length-Conditional Calibration and Abstention...", arXiv 2611.10901, 2026): with a threshold set at 200 tokens, FPR reaches 29% for Binoculars at 10 tokens. English, zero-shot detectors only, no training. — [arXiv](https://arxiv.org/html/2611.10901)
- **Murgia et al. (IEEE Access 2026)** and **Ahmad et al. (2026)** apply adversarial training or augmentation and report high F1/accuracy. Their abstracts do not report a false-positive cost on human text. — [Murgia](https://consensus.app/papers/details/w:de601810-c3a5-4e8c-a718-4ea67bbfcfa7/?utm_source=claude_desktop); [Ahmad](https://consensus.app/papers/details/w:c0344c67-e8ff-4cf0-b3ed-09fa81b3839c/?utm_source=claude_desktop)
- **Sai Teja et al. (IMCOM 2026)**: conventional adversarial training "fails against semantic attacks," with TPR at 1% FPR of 48.8%. FPR is held fixed, so any FPR cost is not visible. — [Consensus record](https://consensus.app/papers/details/w:b760677e-50ed-4dc8-92a7-6f2a2461c593/?utm_source=claude_desktop)
- **RADAR, OUTFOX, ESPERANTO** report robustness at fixed FPR or as F1 and do not analyse how training changes human-side FPR. ESPERANTO uses back-translation only at test time: "we maintain a fixed false positive rate (FPR) of 1%." — [ESPERANTO arXiv 2409.14285](https://arxiv.org/html/2409.14285v1); [OUTFOX](https://consensus.app/papers/details/w:386ac29f-28cc-4b66-ae2a-9d50b44d091b/?utm_source=claude_desktop)
- **GPTZero technical report** (Adam et al., arXiv 2602.13042, v2 Nov 2026):
  - Fine-tunes "on these challenging examples" (bypassers/humanizers). Notes it uses "data augmentation... by transforming the AI texts," i.e. AI-side augmentation.
  - Reports FPR by length (Table 4) and on "<50 words" subsets.
  - Does not frame augmentation as raising short-text FPR. — [arXiv](https://arxiv.org/pdf/2602.13042)

### Inferences
- The thesis must cite DAMAGE (training-side precision cost) and Shill & Nandi (one-sided evaluation hides false accusations; short texts most affected). Without them, a reviewer can fairly say the cost was already known.
- The defensible new part is the measurement:
  - a controlled before/after (plain vs HC) on matched data;
  - 10 model types from naive Bayes (NB) to XLM-R;
  - short-text false alarms specifically (e.g. MuRIL 24%→53%, XLM-R 28%→68%);
  - Bangla.
- DAMAGE shows the cost for one commercial English model at ~300-word chunks. Shill & Nandi show it for attacked human text, not for augmentation-trained models.

### Gaps
- DAMAGE's Table 8 was not checked for a per-length breakdown. It is unknown whether its precision cost concentrates in short texts.
- No paper was found that reports a short-text-specific FPR increase caused by paraphrase-augmented training. This is absence of evidence from ~20 searches/fetches, not proof.

## Q4. Contribution 4: short human hard negatives (HN) offset the cost; HN acts as threshold recalibration for short texts

### Takeaway
**Verdict: NOT NEW as an idea (must cite Pangram, DAMAGE, the Kazakh study, and Janga & Zhan). NEW FOR BANGLA, and incrementally new as a specific, cheap recipe.** The recipe is equal-count, length-targeted (50-90 words) human negatives paired with paraphrase hard cases, shown across 10 model types to remove most of the hard-case cost. The analysis linking HN to short-text threshold recalibration is a useful mechanistic finding that matches the separately published length-conditional calibration work.

### Cited Findings
- **Pangram hard negative mining with synthetic mirrors** (Algorithm 1):
  - The pool consists of human texts. Each round the authors "randomly sample m false positives" (human texts the model flags as AI, "up to 10,000 false positives" per domain), generate an AI "mirror" of each, and retrain.
  - Domain-weighted FPR falls from 2.29% to 0.02% (Table 6).
  - The authors "reject any examples under 50 words long." English domains only for this experiment. — [arXiv 2402.14873](https://arxiv.org/pdf/2402.14873)
- **DAMAGE human-side augmentation**: humanized human documents are added and "we choose to label them as human for the purposes of training." An "Unbalanced" ablation without them is reported in Table 8. This is human-side augmentation against an augmentation-induced FPR cost, which makes it the closest precedent to HN. — [arXiv 2501.03437](https://arxiv.org/pdf/2501.03437)
- **Kazakh study**: "script-augmented and length-matched training" lowers the 50-word FPR at the default threshold from 26.9% to 13.2%. Calibrating thresholds on held-out local human text brings test FPR to 0.8%. — [arXiv 2610.15870](https://arxiv.org/html/2610.15870)
- **Janga & Zhan**: per-length conformal calibration gives "a mean false-positive rate of 5.0% in every detector-length cell from 10 to 200 tokens." Recalibration does not make short text more detectable; abstention is proposed. — [arXiv 2611.10901](https://arxiv.org/html/2611.10901)
- **Group-adaptive thresholds**: "Group-Adaptive Threshold Optimization for Robust AI-Generated Text Detection" (arXiv 2502.04528) sets thresholds per subgroup (e.g. by length). Found by search; full text not read. — [arXiv](https://www.arxiv.org/pdf/2502.04528v5)
- **Typology-Aware Dual-Track** (Park, Lim, Kim; Findings of EMNLP 2026, pp. 17150-17167) uses "hard-negative refinement" in an mDeBERTa branch for Korean, Turkish and Hungarian, with a Human-Polished class. It notes "highly formal human writing is occasionally misclassified." — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.809.pdf)
- **DeTeCtive** (NeurIPS 2024) is contrastive representation learning for detection. Its relation to hard negatives was not verified from the full text. — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a117a3cd54b7affad04618c77c2fb18b-Abstract.html)

### Inferences
How the thesis's HN differs from prior work:
- **Vs Pangram:**
  - Pangram mines the model's own false positives iteratively and pairs each with a synthetic AI mirror. The aim is FPR in high-data domains.
  - Thesis HN is a one-shot, length-targeted set of short human texts added in equal number to the paraphrase hard cases. The aim is the specific FPR cost that hard-case training creates.
  - Pangram excludes texts under 50 words, so it says nothing about the 50-90-word regime.
- **Vs DAMAGE:** DAMAGE's human-side augmentation is humanized (LLM-rewritten) human text. Thesis HN is unmodified short human text. DAMAGE is one English commercial model; the thesis covers 10 model families.
- **Vs Kazakh, Janga & Zhan:** these show length-matching or per-length calibration fixes short-text FPR. The thesis finding that HN "works largely as automatic threshold recalibration for short texts" is consistent with them and should be framed as confirming that mechanism in a trained setting, not as a new discovery.
- **Main new result:** for BanglaBERT full and LoRA, the full recipe (hard cases + hard negatives) beats the plain model on both paraphrase F1 and false alarms (.659→.797 with 29%→24%; .411→.813 with 31%→21%). No paper found shows a both-sides gain from paired AI-side and human-side augmentation across this many model families.

### Gaps
- Not checked whether Pangram's later multilingual updates used hard negative mining for non-English data. The report does not say.

## Q5. Contribution 2: RAiDAR fails in Bangla; writer x rewriter matrix ("edit distance measures source polish, not authorship")

### Takeaway
**Verdict:**
- RAiDAR failing in Bangla (AUC .553): **NEW FOR BANGLA ONLY**. All RAiDAR and L2R experiments are English.
- The 3x3 writer x rewriter matrix and the "polish, not authorship" reading: **NEW (no direct precedent found), but must cite** RAiDAR's cross-model tables, Panickssery et al. (self-recognition), and ARB (2026).

RAiDAR itself rewrote text from several generators with one rewriter and compared rewriters. It neither builds a full writer x rewriter matrix nor tests the self-invariance hypothesis directly.

### Cited Findings
- **RAiDAR (ICLR 2024)**:
  - Hypothesizes that "LLM will produce invariant output when rewriting its own generated text" and that machine text is "less frequently altered upon rewriting."
  - Table 4: GPT-3.5-turbo rewrites text from Ada, Text-Davinci-002, GPT-3.5, GPT-4-turbo and LLaMA 2 ("allowing model A to detect the output of model B").
  - Table 5: compares rewriters; "a larger rewriting language model enhances detection performance."
  - No non-English experiments. — [arXiv 2401.12970](https://arxiv.org/pdf/2401.12970)
- **L2R (ACL 2025)**: fine-tunes Llama-3-8B-Instruct as rewriter so it minimally edits AI text and widens the edit-distance gap. 21 English domains; generators GPT-4o, GPT-3.5-Turbo, Gemini 1.5 Pro, Llama-3-70B. Also tests Gemini 1.5 Pro as RAiDAR rewriter. Language coverage is not discussed as a limitation. — [ACL PDF](https://www.cs.columbia.edu/~junfeng/papers/learn2rewrite-acl25.pdf); [arXiv](https://arxiv.org/abs/2408.04237)
- **Panickssery et al. (NeurIPS 2024)**: GPT-4 and Llama 2 recognize their own outputs above chance, and "we discover a linear correlation between self-recognition capability and the strength of self-preference bias." This is evaluator-side recognition, not rewrite edit distance. — [arXiv 2404.13076](https://arxiv.org/abs/2404.13076v1)
- **ARB (Perrone & Romano 2026)**: 1,800 human sources, each in four versions: human, LLM, LLM-rewritten-human, LLM-rewritten-by-same-LLM. At 1% FPR, detectors miss most human text rewritten by an LLM but catch much of LLM-on-LLM rewriting. Results on standard benchmarks do not carry over to LLM-revised human text. ARB fixes rewriter = writer and does not run a cross-model matrix. — [arXiv 2607.29539](https://arxiv.org/abs/2607.29539)
- **"Distance Learning for Detecting LLM-Generated Text"** (arXiv 2601.21895) is another 2026 rewrite/distance-based detector. Found by search; content not read. — [arXiv](https://arxiv.org/pdf/2601.21895)

### Inferences
- The thesis observation that "all LLMs edit ChatGPT text least" and "only DeepSeek edits its own paraphrase least" directly contradicts RAiDAR's self-invariance hypothesis. That is publishable as a negative result.
- The interpretation (edit distance tracks how polished the source already is) is the thesis's own. It is consistent with ARB's and APT-Eval's finding that LLM-revised text behaves differently from raw text, but no paper found states it.
- Present it with care: 3 LLMs in one language is a small matrix. Phrase it as "evidence that," not "proof."

### Gaps
- Could not read the newer multilingual "Learning Transformation-Induced Representational Differences" paper (arXiv 2611.39357, rate-limited). It may test transformation/rewrite signals across languages and should be checked before final submission.

## Q6. Contribution 5: AI-polished human text is not flagged (AUC ~.50)

### Takeaway
**Verdict: NOT NEW as a topic (must cite APT-Eval, ARB, the Arabic and Kazakh polish studies); NEW FOR BANGLA ONLY.** Watch the direction of the finding:
- In English (APT-Eval) and Arabic, detectors over-flag lightly polished human text.
- ARB (2026) and the Kazakh study find most LLM-revised human text is not flagged, which agrees with the thesis.
- The thesis should state which pair its AUC ~.50 compares (polished-human vs original-human, or vs AI) and place itself against this split literature.

### Cited Findings
- **APT-Eval** (Saha & Feizi, "Almost AI, Almost Human: The Challenge of Detecting AI-Polished Writing," Findings of ACL 2025, pp. 25414-25431, doi 10.18653/v1/2025.findings-acl.1303): 12 detectors, ~15K samples at varying levels of AI involvement. Detectors "frequently flag even minimally polished text as AI-generated" and struggle to tell degrees of AI involvement apart. — [ACL Anthology](https://aclanthology.org/2025.findings-acl.1303)
- **Arabic** (Almohaimeed et al., "AI Text Detectors and the Misclassification of Slightly Polished Arabic Text," arXiv 2511.16690v2, Dec 2025):
  - Ar-APT: 400 human articles polished by 10 LLMs at 10/25/50/75%, 16,400 samples.
  - Claude-4 Sonnet as detector falls from 83.51% to 57.63% accuracy under 10% LLaMA-3 polishing.
  - Originality.AI falls to 12% on 10%-polished text. The abstract (92%) and body (96%) give inconsistent baselines.
  - No training fix is proposed. — [arXiv](https://arxiv.org/pdf/2511.16690)
- **ARB (2026)**: detectors at 1% FPR "missed most human text that an LLM had rewritten." — [arXiv 2607.29539](https://arxiv.org/abs/2607.29539)
- **Kazakh study**: at the calibrated threshold, mDeBERTa flags 7.7% of AI-polished human passages. — [arXiv 2610.15870](https://arxiv.org/html/2610.15870)
- **GPTZero**: has an explicit "Polished" class with a similarity filter, chosen to "minimize risk of misclassifying human texts as polished." — [arXiv 2602.13042](https://arxiv.org/pdf/2602.13042)
- **Shill & Nandi**: DetectRL "polishing" is among the attacks applied to human text in two-sided evaluation. — [arXiv HTML](https://arxiv.org/html/2610.18151)
- **Mixed authorship**: "Typology-Aware Dual-Track" (EMNLP Findings 2026) uses a 4-class scheme including Human-Polished. — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.809.pdf)

### Inferences
- If AUC ~.50 means polished human cannot be told apart from untouched human, detectors are blind to light polishing. That matches ARB and the Kazakh study, and is the opposite of APT-Eval and the Arabic paper. The thesis can frame it as the Bangla data point in an unresolved cross-lingual disagreement.

### Gaps
- No Bangla polished-text study was found besides Rupa & Roy's "AI-rewritten" benchmark. That benchmark rewrites whole texts and reports no detector results.

## Q7. Contribution 6: a 1 MB char-CNN with hard cases and hard negatives matches BanglaBERT full on paraphrase F1 (.655 vs .659)

### Takeaway
**Verdict: NEW FOR BANGLA ONLY (minor, engineering-level).** No paper found reports a tiny character-level model matching a fine-tuned Bangla transformer on paraphrased AI text. Simple models are known to be competitive elsewhere, so present this as a practical efficiency finding, not a headline.

### Cited Findings
- Tasnim & Khondoker 2026: a TF-IDF baseline outperformed embedding-based approaches (83.14% accuracy), and LightGBM lost 2.52% F1 under paraphrase. Apparently English data. — [BRAC](https://dspace.bracu.ac.bd/items/14fd7e87-9e13-42e5-accf-350a65c5768b)
- BanglaMGT-Bench proposes SARD, a tokenizer-free stylometric detector, as an alternative to fine-tuned encoders for Bangla. No numbers are public. — [GitHub](https://github.com/MIHMahmudEli/banglamgt)

### Inferences
- Both models sit at ~.66 paraphrase F1. Frame the result as "the recipe, not the model size, drives paraphrase robustness," not "small models are as good."

### Gaps
- SARD vs fine-tuned encoder numbers are not public, so a direct Bangla comparison is not possible.

## Q8. Is there non-English paraphrase-robust training with a false-alarm audit? And the proposed novelty sentence

### Takeaway
No non-English (or Bangla) work found both trains for paraphrase robustness and audits human-side false alarms before and after.
- The non-English works found (IndicDetect, TRIDENT/SHAKTI, DetectRL-X, BanglaMGT-Bench, Islam et al., Kazakh) either evaluate attacks without robust training, or audit FPR without paraphrase training.
- The Kazakh study comes closest on the false-alarm side, but its augmentation targets script and length, not paraphrase.
- English precedents (DAMAGE, Pangram, Shill & Nandi) cover parts of contributions 3 and 4 and must be cited.

### Cited Findings
- **TRIDENT/SHAKTI** (Agrahari, Kumar, Singh; Hindi; arXiv 2610.41232):
  - Adversarial transformations are used for evaluation only. TRIDENT-S is "training-free."
  - Accuracy drops to 0.52 under misspelling.
  - No human-side FPR audit is visible; LLM texts under ~1,000 characters are excluded. — [arXiv](https://arxiv.org/pdf/2610.41232)
- **IndicDetect**: back-translation attack only; no robust training; minimum 400 tokens. — [arXiv 2608.29919](https://arxiv.org/pdf/2608.29919)
- **DetectRL-X**: attacks only stress-test detectors; no per-attack human FPR. — [arXiv 2605.15518](https://arxiv.org/pdf/2605.15518)
- **Kazakh study**: FPR audit and length-matched training, no paraphrase training. — [arXiv 2610.15870](https://arxiv.org/html/2610.15870)
- **Other found but unread**:
  - Urdu: "AI-Generated Text Detection in Low-Resource Languages: A Case Study on Urdu," arXiv 2510.16573. — [arXiv](https://arxiv.org/abs/2510.16573)
  - Arabic: AbjadGenEval shared-task papers. — [ACL Anthology](https://aclanthology.org/2026.abjadnlp-1.56.pdf)
  - M-DAIGT shared task, arXiv 2511.11340. — [arXiv](https://arxiv.org/pdf/2511.11340)

### Inferences
**Proposed single most defensible novelty sentence:**
> "To our knowledge, this is the first study of AI-text detection in Bangla, and among the first in any language, to evaluate paraphrase-robust training on both sides: across ten detector families, from naive Bayes to BanglaBERT, we show that adding paraphrased-AI hard cases raises paraphrase detection but sharply raises false alarms on short human texts, and that adding an equal number of short human hard negatives removes most of that cost, largely by recalibrating the short-text decision threshold, so that BanglaBERT improves on both paraphrase F1 and false-alarm rate."

The sentence needs these citations in the same paragraph:
- DAMAGE (Masrour et al. 2025): augmentation precision cost and human-side augmentation;
- Pangram (Emi & Spero 2024): hard negative mining;
- Shill & Nandi (2026): one-sided evaluation;
- Janga & Zhan (2026) and the Kazakh study (2026): length calibration.

Secondary claims to state as Bangla-specific or as findings, not as headline novelty:
- the RAiDAR failure and the writer x rewriter result (genuinely new evidence, but small and single-language);
- the benchmark;
- the polished-text blind spot;
- char-CNN parity.

### Gaps
- Verdicts rest on ~25 searches and fetches as of 2026-12-07. Unreviewed late-2026 preprints, and the full texts of 2611.39357, 2502.04528, 2601.21895 and 2510.16573, could still overlap.
- Islam et al. (2512.21709) full text could not be read (arXiv rate limit).
