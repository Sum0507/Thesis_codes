# Builds Thesis_FINAL_notes_v9.docx (final version after the 7 Dec audit). Charts: charts9.py.
import docx
from docx.shared import Pt, Cm, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
OUT='/tmp/claude-0/-home-user/63f2e648-8eba-5c13-9082-845e448af74e/scratchpad/doc9/'
d=docx.Document(); sec=d.sections[0]; sec.left_margin=sec.right_margin=Cm(2); sec.top_margin=sec.bottom_margin=Cm(1.8)
st=d.styles['Normal']; st.font.name='Calibri'; st.font.size=Pt(10.5)
for h in ('Heading 1','Heading 2','Title'): d.styles[h].font.color.rgb=RGBColor(0x1f,0x3a,0x5f)
def shade(cell,hexc):
    tcPr=cell._tc.get_or_add_tcPr(); sh=OxmlElement('w:shd'); sh.set(qn('w:val'),'clear'); sh.set(qn('w:color'),'auto'); sh.set(qn('w:fill'),hexc); tcPr.append(sh)
def P(t,b=False,i=False,size=None,color=None):
    p=d.add_paragraph(); r=p.add_run(t); r.bold=b; r.italic=i
    if size: r.font.size=Pt(size)
    if color: r.font.color.rgb=RGBColor.from_string(color)
    return p
def BOX(title,lines,fill='EAF0F6'):
    t=d.add_table(rows=1,cols=1); c=t.cell(0,0); shade(c,fill)
    p=c.paragraphs[0]; r=p.add_run(title); r.bold=True; r.font.color.rgb=RGBColor(0x1f,0x3a,0x5f)
    for ln in lines:
        q=c.add_paragraph(); q.add_run(ln).font.size=Pt(10)
    d.add_paragraph()
def T(rows,hl=None,colorcol=None,widths=None):
    t=d.add_table(rows=len(rows),cols=len(rows[0])); t.style='Table Grid'
    for i,row in enumerate(rows):
        for j,c in enumerate(row):
            cell=t.cell(i,j); cell.text=str(c)
            for p in cell.paragraphs:
                for run in p.runs: run.font.size=Pt(9); run.bold=(i==0) or (hl is not None and i in hl)
            if i==0:
                shade(cell,'1F3A5F')
                for run in cell.paragraphs[0].runs: run.font.color.rgb=RGBColor(255,255,255)
            elif hl and i in hl: shade(cell,'EAF0F6')
            if colorcol is not None and j==colorcol and i>0:
                shade(cell,{'KEEP':'D9EAD3','ONE':'FFF2CC','CUT':'F4CCCC','PEND':'E8E8E8','SOLID':'D9EAD3','WITH':'FFF2CC','DROPPED':'F4CCCC'}[str(c).split()[0]])
    d.add_paragraph(); return t
def IMG(f,w=16.5,cap=None):
    d.add_picture(OUT+f,width=Cm(w))
    if cap: P(cap,i=True,size=8.5,color='555555')
def B(t): d.add_paragraph(t,style='List Bullet')
def H1(t): d.add_heading(t,1)
def H2(t): d.add_heading(t,2)

# ---------------- cover ----------------
d.add_heading('Paraphrase-Robust Detection of AI-Generated Bangla Text',0)
P('Final explanation, version 9 (7 December 2026), written after a full audit of the data, splits, code, results and literature. Plain words. Every number comes from a saved result file, and each one says its basis (seed 42 or 3 seeds, all 5 folds or one fold).',i=True)
P('Status: all experiments are finished and frozen. The lead claim (Section 1) was chosen on 7 December. Full audit report: final-audit/Thesis_final_audit_and_novelty.md.',b=True)

H1('1. The story on one page')
IMG('v9_flow.png',16.5,'Figure 1. Three questions, in order. Each answer decides the next question.')
BOX('THE ONE STRONG CLAIM (no "but")',[
 'Training with paraphrase hard cases plus short human hard negatives raised paraphrase-set macro-F1 AND AUC over the plain detector for all 10 model types we tested, in all 60 held-out-AI fold runs, and every gain is statistically significant.',
 'The 10 models: LR, SVM, RF and NB on character TF-IDF, a 1 MB character CNN, and five transformers (BanglaBERT full and LoRA, MuRIL, IndicBERT v2, XLM-R full). AUC gains run from +.02 (NB) to +.37 (BanglaBERT LoRA). Basis: transformers and classical models seed 42 against Track A seed 42; CNN 3 seeds; all 5 folds.',
 'Why AUC first: AUC needs no threshold, so nobody can say "you only moved the threshold". The gain also holds in the ChatGPT fold alone, the one fold where the paraphrasing AI was never seen in training (for example BanglaBERT full F1 .612 to .766, AUC .669 to .823).'],fill='DCE8F3')
IMG('v9_claim.png',16,'Figure A. The lead claim. Every model ranks paraphrased AI above human text better after the recipe. Grey dot = plain model, navy dot = + hard cases + hard negatives. The dotted line is a coin flip. BanglaBERT LoRA starts at a coin flip, so its big gain partly repairs a broken baseline.')
BOX('The novelty sentence to use with it',[
 'To our knowledge, this is the first Bangla study, and the first outside English that we found, to train AI-text detectors on paraphrase hard cases and to measure false alarms on human text before and after that training, across ten detector families from naive Bayes to BanglaBERT.',
 'Cite in the same paragraph: DAMAGE (2025), Pangram (2024), Shill and Nandi (2026), the Kazakh short-text study (2026) and Janga and Zhan (2026). See Section 8.'])
P('Every other finding, and how strong it is:',b=True)
T([['Level','Finding'],
 ['SOLID','All 13 existing detectors: .93 to .99 macro-F1 on normal text from an unseen AI, only .41 to .66 on paraphrased text (3-seed mean where available, 5 folds).'],
 ['SOLID','Hard cases alone also raise paraphrase F1 and AUC on all 10 models.'],
 ['SOLID','Every AI rewriter edits ChatGPT text least (9 of 9 comparisons).'],
 ['WITH A BUT','Hard cases raise false alarms on short human text on 9 of 10 models (not significant for BanglaBERT LoRA).'],
 ['WITH A BUT','Hard negatives lower false alarms again on 10 of 10 models compared with hard cases alone. But fewer AI texts are caught too, and on transformers it works mostly like an automatic threshold move.'],
 ['WITH A BUT','False alarms end BELOW the plain model on only 3 of 10 models: BanglaBERT full (29% to 24%), BanglaBERT LoRA (31% to 21%) and RF (37% to 19%). For BanglaBERT full this win depends on the baseline seed: Track A seed 44 is also at 23.7%.'],
 ['WITH A BUT','Normal-text cost is small on average (transformers 0.8 to 1.5 points) but 2.7 to 6.7 points in the Gemini fold.'],
 ['WITH A BUT','Rewriting (RAiDAR) fails: AUC .553 (older data); only DeepSeek clearly recognises its own text; Gemini does not.'],
 ['WITH A BUT','AI-polished human text is not flagged more than the original (AUC about .50), but plain humans are already flagged 13% to 66% on these very short texts.'],
 ['DROPPED','"BanglaBERT wins on both sides" as a headline (seed-dependent), "hard negatives raise F1 everywhere" (NB gets worse), "contrastive model D helps" (AUC falls), "an AI edits its own text least" as a general rule.']],colorcol=0)
H1('2. Words you need')
T([['Word','What it means here'],
 ['AI text / human text','Text written by an AI model / by a person. Label 1 = AI, label 0 = human.'],
 ['Paraphrase','An AI rewrites a text to hide that it came from an AI (changes words, keeps meaning).'],
 ['Leave-one-generator-out','We train on five AI writers and test on the sixth. The model never sees the test AI. This is how we check a new AI.'],
 ['Hard case','A pair (human text, its paraphrase). We add the paraphrase to training with label AI. It teaches the model that paraphrased AI is still AI.'],
 ['Hard negative','A short human snippet (50 to 90 words) from other human training texts, labelled human. It teaches the model that short human text is still human.'],
 ['False alarm (FA)','A human text the detector says is AI. Share = % of human texts flagged.'],
 ['Caught (recall)','Share of AI texts the detector flags as AI.'],
 ['Macro-F1','Average F1 over the AI and human classes. 1.0 is perfect, .5 is a coin flip.'],
 ['AUC','How well scores rank AI above human, over all thresholds. .5 = chance, 1.0 = perfect.'],
 ['Caught at 5% FA (oracle)','Move the threshold so only 5% of the test human texts are flagged, then count the AI texts still caught. The threshold is picked on the test set itself, so this is an upper bound, not a real operating point.'],
 ['Paired test / bootstrap','We compare two models on the same texts and resample the paraphrase pairs 2,000 times. A 95% range that excludes zero means a real difference. It measures noise from the test texts, not from training (seed) noise.'],
 ['Track A / Track B','Track A = the benchmark of 13 existing models. Track B = rewriting (RAiDAR). Our method is named after its content: hard cases and hard negatives.']],
 widths=None)

H1('3. Question 1: do existing detectors work?')
P('Setup. Dataset v4: 14,114 texts (12,180 main, 1,934 paraphrase set), cleaned from 20,601 (duplicates, very short texts, bylines and boilerplate removed). Five folds: each fold holds out one AI writer (Gemini, ChatGPT, DeepSeek, Grok-4 Fast, or a group of others). Near-copies of a text never sit on both sides of a split. 13 models; 137 transformer runs plus 50 classical runs (187 in total); seeds 42, 43, 44 for the base transformers.')
T([['What we measured','Result'],
 ['Normal AI text from an unseen writer (macro-F1)','.93 to .99 for all 13 models (best BanglaBERT LoRA .988)'],
 ['Paraphrased AI text (macro-F1, all five folds)','.41 to .66 (3-seed mean). Best existing model: BanglaBERT full .659'],
 ['Paraphrased AI caught at 5% false alarms (oracle threshold)','Best existing model at 256 tokens: 15.8% (3-seed mean)'],
 ['Where the detectors fail','Paraphrased text and short texts. Grok-4 Fast is easiest, Gemini hardest on normal text.']])
BOX('What this means in plain words',['Models that look perfect on normal AI text miss most paraphrased AI text. Accuracy on normal text hides this gap. This is our first claim.'])
BOX('Limits to say out loud',['Human texts come from two news sources and are older than the AI texts. Part of what the model learns may be "news style and date", not "human versus AI". Hiding years and digits changes results by at most .014 (Track A masking check).',
 'The paraphrase test has 819 complete human–paraphrase pairs (1,934 rows), mostly from one AI (ChatGPT). Short texts are weak for every model.'])

H1('4. Question 2: does rewriting (RAiDAR) work?')
P('Idea. Ask an AI to rewrite the text. If the text was already AI, the AI should change it less. Measure how much it changed (character, word or grapheme edit distance).')
T([['Test','Result','Plain meaning'],
 ['RAiDAR on the 1,000-text set (word distance)','AUC .553 (char .523, grapheme .521)','Barely better than a coin flip'],
 ['Same test, only texts still in the final dataset (969 of 1,000)','AUC .560. Gemini fold .795, others .41 to .57','Same answer on the final data'],
 ['Cross-rewriter, 3 AIs (Gemini, DeepSeek, ChatGPT), 300 topics: each AI paraphrases, then each AI "fixes" every version','Table below and Figure 2','Self-recognition is AI-specific'],
 ['DeepSeek edits its own text','0.27 of its human-text edits, vs 0.80 (Gemini) and 0.45 (ChatGPT); both ranges above zero (213 topics)','DeepSeek recognises its own text (yes)'],
 ['ChatGPT edits its own text','0.19, vs Gemini 0.43 (range above zero) but DeepSeek 0.12 (lower than ChatGPT itself)','Partly: ChatGPT text is left alone by everyone'],
 ['Gemini edits its own text','0.98, higher than DeepSeek 0.86 and ChatGPT 0.56','No self-recognition'],
 ['Raw % of letters changed on ChatGPT text','Gemini 1.1%, DeepSeek 0.2%, ChatGPT 1.4% (vs human text 2.6%, 1.8%, 7.4%)','Every AI edits ChatGPT text least']])
IMG('v9_cross.png',12,'Figure 2. How much each AI (row) edits a text written by each AI (column), as a share of how much it edits human text. Orange boxes = an AI editing its own text. DeepSeek\'s own box (0.29) is far below the others in its column; Gemini\'s (0.98) is the highest in its column. The whole ChatGPT column is low: every AI leaves ChatGPT text mostly untouched. The figure uses every topic available for each cell; the table above uses only topics with all cells filled, so its numbers differ slightly (for example 0.27 instead of 0.29).')
P('Does the pattern "an AI changes its own text least, then other AI text, then human text" hold for every AI? Checked on the 219 topics where no AI copied (213 for ChatGPT rows), % of letters changed:',b=True)
T([['Rewriter','Human text','Gemini text','DeepSeek text','ChatGPT text','Own text last?'],
 ['Gemini','2.91','2.76 (own)','2.48','1.23','No: it edits its own text more than the other two AIs\' text'],
 ['DeepSeek','2.07','1.63','0.54 (own)','0.23','Almost: below human and Gemini text, but ChatGPT text is edited even less'],
 ['ChatGPT','7.87','4.19','3.51','1.32 (own)','Yes, full order, but every AI edits ChatGPT text least, so this does not prove self-recognition']])
P('So the part "AI text is changed less than human text" holds for all three AIs (p < .001; one exception: DeepSeek on Gemini text, p = .31). The part "own text least" does not hold in general.')
BOX('Why it fails (our interpretation, not proven)',['Rewriting distance measures how polished or styled a text is, not who wrote it. AIs differ in how much they change text. So the "change" signal works only when the rewriter matches the writer, and only for DeepSeek.'])
BOX('Limits to say out loud',['Free chat interfaces, one run per text, 300 topics. DeepSeek copied 81 texts instead of paraphrasing them, so DeepSeek comparisons use 213 topics. ChatGPT was added last (only to the 3-AI file). The ChatGPT result is mixed because DeepSeek edits ChatGPT text even less than ChatGPT does.'])

H1('5. Question 3: do hard cases and hard negatives fix it?')
H2('5.1 The recipe, in words')
B('Hard cases: 2,570 (human text, paraphrase) pairs, made with BanglaT5, back-translation and Gemini. A pair is used only if its human text is in that fold\'s training data. Test texts are never used.')
B('Hard negatives: the same number of short human snippets (50 to 90 words) from other training humans. This is what keeps false alarms down on short human text.')
B('Three conditions: plain (the Track A recipe), plus hard cases, plus hard cases and hard negatives.')
B('Ten models: 4 classical (LR, SVM, RF, NB on character TF-IDF), the 1 MB CNN, and the 5 strongest Track A transformers (BanglaBERT full and LoRA, MuRIL, IndicBERT v2, XLM-R full). Same folds, same settings and the same 256-token limit as Track A.')

H2('5.2 Results on the paraphrase set (all five folds)')
IMG('v9_para_f1.png',16,'Figure 3. Paraphrase macro-F1. Classical models: seed 42, CPU. CNN: three seeds. The five transformers are in Figure 4 and Section 5.6.')
T([['Model','Plain','+ hard cases','+ hard cases + hard negatives'],
 ['LR (TF-IDF)','.543','.633','.640'],
 ['SVM (TF-IDF)','.579','.674','.686'],
 ['RF (TF-IDF)','.601','.643','.648'],
 ['NB (TF-IDF)','.551','.580','.569'],
 ['CNN, 1 MB','.541','.639','.655 (3 seeds: .655 ± .008)'],
 ['BanglaBERT full (seed 42)','.659','.748','.797'],
 ['BanglaBERT LoRA (seed 42)','.411','.783','.813'],
 ['IndicBERT v2 (seed 42)','.599','.724','.761'],
 ['MuRIL (seed 42)','.613','.700','.756'],
 ['XLM-R full (seed 42)','.575','.595','.656']],hl=[5,6,7])
IMG('v9_big.png',16.5,'Figure 4. The five transformers. Left: paraphrase F1. Right: false alarms on human texts. Hard cases raise both; hard negatives keep the F1 gain and pull false alarms back down. For both BanglaBERT models, false alarms end below Track A seed 42 (for BanglaBERT full, Track A seed 44 is equally low, 23.7%).')

H2('5.3 The hidden cost: false alarms')
IMG('v9_fa.png',16,'Figure 5. Share of human texts wrongly flagged as AI on the paraphrase set. Hard cases push this up a lot. Hard negatives bring it back down.')
P('Plain words: hard cases teach the model that AI text can be short and "unpolished". Short human texts then start to look AI-like. Hard negatives teach the model that short human text is human. The fix comes from training data alone.')
P('The same happens on the five transformers. Hard cases raise false alarms by 3 to 40 points above Track A. Hard negatives cut them again by 12 to 19 points. For both BanglaBERT models the end result is fewer false alarms than Track A seed 42. Across all 10 models, false alarms end below the plain model on only 3 (BanglaBERT full, LoRA, RF), so this is reported as a cost plus a partial fix.')

H2('5.4 Hard negatives: is it just a threshold change?')
P('An examiner will ask: why not raise the threshold from 0.5? We tested that. At the same false-alarm rate, a hard-case-only model with its threshold moved catches less AI than the hard-negative model.')
T([['Model','Gain from hard negatives at the same false-alarm rate','Significant?'],
 ['CNN (3 seeds)','+1.3 points','Yes (p = .008)'],
 ['LR','+2.7 points','Yes (p = .001)'],
 ['SVM','+5.0 points','Yes (p = .001)'],
 ['RF','+2.9 points','Yes (p = .02)'],
 ['NB','0 points','No']])
P('Transformers (seed 42): here the hard-only model with a moved threshold catches about the same as the hard-negative model (−1 to +3 points). So for big models, hard negatives work as automatic re-calibration.')
P('Honest reading: hard negatives mostly re-tune the model for short texts, with a small real extra gain on the classical models and the CNN. Their practical value: they find the right threshold from training data alone, without any labelled human texts from the test set. Both parts are reported.')

H2('5.5 Cost: short AI text is missed a little more')
T([['Model (normal unseen-writer test)','AI texts under 100 words caught: + hard cases','AI texts under 100 words caught: + hard negatives','Long AI texts (200+ words)'],
 ['CNN','96.6%','93.1%','within 2 points'],
 ['SVM','96.3%','93.4%','within 2 points'],
 ['LR','92.5%','90.5%','within 2 points'],
 ['NB','95.3%','92.3%','within 2 points'],
 ['RF','98.9%','89.1%','within 2 points']],hl=[])
P('Transformers lose at most 2 points on short AI text (BanglaBERT full 99.1% to 97.1%; the other four 1.3 points or less).')
P('Normal unseen-AI test (seed 42, 5 folds): transformers lose 0.8 to 1.5 F1 points on average (BanglaBERT full .984 to .976, LoRA .987 to .972). In the Gemini fold all five lose 2.7 to 6.7 points. This is the price for fewer false alarms on short human text and must be stated.')

H2('5.6 All model types: the paired tests')
T([['Comparison (same texts)','Paraphrase F1 change (95% range)','False-alarm change','Note'],
 ['SVM: Track A plain → + hard + HN','+.107 (.094 to .121), p < .001','+0.1 points (no real change)','AUC +.116'],
 ['RF: Track A plain → + hard + HN','+.047 (.035 to .060), p < .001','−17.4 points','Fewer false alarms than the Track A model'],
 ['LR: Track A plain → + hard + HN','+.097 (.083 to .111), p < .001','+6.5 points',''],
 ['NB: Track A plain → + hard + HN','+.018 (.011 to .026), p < .001','+3.7 points','Smallest gain'],
 ['CNN: plain → + hard','+.098 (.083 to .112), p < .001','+19.6 points','Cost of hard cases'],
 ['CNN: + hard → + hard + HN','+.017 (.010 to .023), p < .001','−11.2 points (−12.3 to −10.2)','The fix'],
 ['BanglaBERT: A (plain) → B (+ hard)','+.108 (.093 to .122), p < .001','+13 points','Own training loop, 5 folds, 3 seeds'],
 ['BanglaBERT: B → D (+ contrastive)','+.006 (.001 to .011)','−2.3 points','D adds nothing useful; AUC lower'],
 ['BanglaBERT full: Track A → + hard + HN (seed 42)','+.138 (.124 to .151), p < .001','−5.6 points (−7.8 to −3.3)','Fewer false alarms than Track A'],
 ['BanglaBERT LoRA: Track A → + hard + HN','+.402 (.383 to .421), p < .001','−9.8 points (−12.5 to −7.1)','Fewer false alarms; Track A LoRA was weak (.411)'],
 ['IndicBERT v2: Track A → + hard + HN','+.162 (.145 to .178), p < .001','+3.8 points (+1.0 to +6.8)',''],
 ['MuRIL: Track A → + hard + HN','+.143 (.126 to .161), p < .001','+12.8 points (+9.9 to +15.8)',''],
 ['XLM-R full: Track A → + hard + HN','+.081 (.063 to .100), p < .001','+26.8 points (+23.7 to +29.8)','Weakest; hard cases alone gave only +.020'],
 ['All 5 transformers: + hard → + hard + HN','+.030 to +.061, all p < .001','−12.4 to −19.0 points, all significant','The fix works on big models too']],colorcol=None)
P('Every Track A comparison uses Track A\'s own saved predictions (pred_v4.pkl, seed 42) on the same 1,934 paraphrase-set texts. Normal-text F1 for the transformers falls by 0.8 to 1.5 points (for example BanglaBERT full .984 to .976; Gemini fold up to 6.7 points). The 95% ranges cover test-text noise; the recipe runs have one seed (the CNN has 3).')

H2('5.7 Two-sided test: AI-polished human text')
P('Setup. 200 human texts. Each one was (a) lightly polished by Gemini or DeepSeek (about 2 to 3% of letters changed), or (b) fully paraphrased by Gemini or DeepSeek. Texts are about 36 words long (cut at 350 letters).')
T([['Detector','Human text flagged (plain → + hard → + hard + HN)','AUC: human vs polished human','AUC: human vs Gemini paraphrase (plain → hard → HN)'],
 ['RF','52% → 66% → 13%','.49 to .52 (no difference)','.56 → .63 → .66'],
 ['SVM','16% → 57% → 30%','.50 to .52','.58 → .60 → .64'],
 ['LR','18% → 44% → 24%','.50 to .51','.58 → .58 → .62'],
 ['CNN','48% → 54% → 38%','.49 to .53','.64 → .72 → .70'],
 ['BanglaBERT (Track A)','34% (plain only)','.47 to .50','.65']],hl=[])
BOX('What this shows',['Polishing a human text does not get it flagged, so hard-case training does not punish a student who only lets an AI fix spelling. This is the two-sided check, and it passes.',
 'For paraphrases, the gain is clear for Gemini. DeepSeek paraphrases are harder for our detectors (CNN .63 → .63 → .65, SVM .57 → .59 → .60).',
 'Caution: about 600 of the hard cases were themselves made by Gemini, so Gemini is not a fully new paraphraser here. DeepSeek is the truly new one.',
 'Caution: the texts are very short (about 35 words, shorter than any training text), the models saw Gemini and DeepSeek text in training, one seed, and only 142 of 200 DeepSeek paraphrases exist. The AUC compares polished human text with the same human text unpolished.'])

H2('5.8 Which hard cases, and how many? (one seed, CNN)')
IMG('v9_ablation.png',16,'Figure 5. Left: more hard cases help, up to 100%. Right: free BanglaT5 or back-translation paraphrases work as well as or better than paid Gemini ones.')
P('Plain words: you do not need to pay for the paraphrases. Free methods are as good, so the recipe is cheap to reuse.')

H2('5.9 Comparison at 5% false alarms (oracle threshold, upper bound)')
T([['Model','Paraphrased AI caught at 5% false alarms'],
 ['Best existing Track A model (256 tokens, mean of 3 seeds)','15.8%'],
 ['Best existing Track A model, seed 42 only (BanglaBERT full)','19.4%'],
 ['BanglaBERT full + hard cases (seed 42)','39.8%'],
 ['BanglaBERT full + hard cases + hard negatives (seed 42)','35.2%'],
 ['BanglaBERT LoRA + hard cases + hard negatives (seed 42)','26.6%'],
 ['CNN + hard cases','20.8%'],
 ['CNN + hard cases + hard negatives (3 seeds)','22.9%']])
P('Hard negatives lower this number a little for BanglaBERT full (−4.5 points, p = .02) and raise it for BanglaBERT LoRA (+10.2 points, p = .008); for the other three the change is not significant. Compare seed 42 with seed 42.')
P('The 5% threshold is chosen on the test humans themselves, for every model alike. So these numbers are upper bounds for comparing models, not what a real user would get. No validation threshold was applied to the paraphrase set.')
P('Qualify this claim always with "256 tokens". One existing model (BanglaBERT full, 512 tokens, Gemini fold only, one run) reaches 23.1%, so we do not claim the 512-token case.')

H2('5.10 Outside check: the recipe does NOT transfer (limitation)')
P('On an outside set of 4,008 texts from literature and textbooks (Rupa and Roy, Data in Brief 2026), hard cases raise false alarms from 27% to 66%, and the F1 falls (.560 → .539). BanglaBERT (no hard cases) is still better on every paraphrase source. The dataset has been removed from Mendeley by its authors, so this result can be reported only with the supervisor\'s permission. It is written up as a limitation.')

H1('6. Final audit: are the data, splits and code sound?')
P('On 7 December the whole pipeline was checked again from the files, not from notes: the folds were rebuilt from the code and compared row by row with every saved prediction file.')
T([['Fold held out','Train','Validation','Test (AI / human)'],
 ['Gemini','6,673','741','1,500 / 1,500'],
 ['ChatGPT','8,989','997','1,096 / 1,096'],
 ['DeepSeek','10,088','1,120','486 / 486'],
 ['Grok-4 Fast','10,551','1,171','229 / 229'],
 ['Others','10,333','1,147','350 / 350']])
T([['Check','Result'],
 ['Folds the same in every script?','Yes. Every saved prediction file has exactly the Track A test and validation rows (0 mismatches).'],
 ['Test sets balanced?','Yes, exactly 1:1 in every fold.'],
 ['Paraphrase set leaks into training?','No. No main text is a near-copy of a paraphrase-set text (highest similarity below 0.5).'],
 ['Hard cases leak?','No. A pair is added only if its human text is in that fold\'s training data; Gemini pairs are dropped in the Gemini fold. 360 pairs come from paraphrase-set humans and are never used.'],
 ['Hard negatives leak?','No. Taken only from that fold\'s training humans.'],
 ['Same metrics everywhere?','Yes, same code for macro-F1, AUC, false alarms and caught at 5% (oracle).']],colorcol=None)
BOX('Caveats the audit found (write them in the report)',[
 '1,280 AI rows have an "Unknown" generator and sit in training in every fold. If some came from the held-out AI, a little of it is seen. This cannot be checked.',
 'Grok-4.1 Fast is in training in the Grok-4 Fast fold, and the reverse in the Others fold (sibling models).',
 'The paraphrase set was made by ChatGPT only, and ChatGPT is a training AI in 4 of the 5 folds. The ChatGPT fold alone is the fully unseen case; the lead claim holds there too.',
 '90% of paraphrase-set texts are under 100 words (main set: 15%), so part of the paraphrase gap is a short-text effect. 15 of the 819 pairs are 99% identical to their human text (label noise).',
 'The hard-case snippet length (50 to 90 words) was chosen to match the paraphrase set. 21 snippets still carry reference marks like [১].',
 'BanglaBERT A/B/D (teammate) used its own training loop, so A (.620) is a different baseline from Track A BanglaBERT full (.659). Never mix them.'])

H1('7. What an examiner will probably ask')
T([['Question','Short answer'],
 ['Did you invent hard-case training?','No. Paraphrase training is RADAR (2023). DAMAGE (2025, English) already saw that training on rewritten AI text raises false alarms. Hard negatives exist too (Pangram 2024). Ours: first in Bangla, tested on 10 model families, with the false-alarm cost measured on short human text and reduced with hard negatives.'],
 ['Why lead with AUC?','AUC needs no threshold. The gain in AUC on all 10 models shows real better ranking, not a moved cut-off.'],
 ['Why not just raise the threshold?','We tested it (5.4). For classical models and the CNN, hard negatives beat a moved threshold by 0 to 5 points; for transformers they equal it. Their value is finding that threshold from training data alone.'],
 ['Is one seed enough?','The recipe runs on the transformers and classical models are seed 42, compared with Track A seed 42 on the same texts. The gains are much bigger than Track A\'s own seed spread (BanglaBERT full .622 to .695 vs .797 with the recipe), and the recipe model beats all three Track A seeds in every fold for BanglaBERT full, LoRA and XLM-R. Small differences (for example hard negatives on top of hard cases) still need more seeds.'],
 ['Your paraphrase test is mostly seen AI?','Yes, ChatGPT is in training in 4 of 5 folds. The ChatGPT fold alone is unseen, and the gain holds there for all 10 models (BanglaBERT full F1 .612 to .766).'],
 ['Islam et al. report about 91% on Bangla paraphrases. Why only .41 to .66 here?','They train and test on paraphrases from the same AI with a random split. We hold out the AI and never train on the paraphrase set.'],
 ['Does polishing fool your detector?','Light AI polishing does not get a human text flagged (5.7).'],
 ['Why does rewriting fail?','The amount of editing follows how polished a text already is, not who wrote it. Every AI leaves ChatGPT text alone; only DeepSeek clearly recognises its own text (Section 4).'],
 ['Is the dataset clean?','Leak-free and checked row by row (Section 6). Caveats: two news sources and a date gap, Unknown-generator rows, short paraphrase set.'],
 ['Can it be used for real?','Not as a verdict. Short human texts are still flagged too often (21% to 55% on the paraphrase set). A screening tool with human review.']])

H1('8. Novelty against the literature (checked 7 December)')
T([['Work','What they did','What is new here'],
 ['RADAR (Hu et al., NeurIPS 2023)','Trains English detectors against a paraphraser','Bangla; hard cases on 10 model families with a false-alarm check'],
 ['DAMAGE (Masrour et al., GenAIDetect 2025)','Training on all humanizers raised false positives (3.47% to 6.00%); adds rewritten human text as human','Closest prior work. We measure the same kind of cost on 10 model types, on short text, in Bangla, with unedited human snippets as the fix'],
 ['Pangram (2024)','Hard-negative mining: AI mirrors of human false positives; drops texts under 50 words','Our negatives are short human snippets, equal in number to the hard cases'],
 ['Shill and Nandi (2026)','Attacking only AI text hides false accusations; English, no training','We show the same hidden cost appears when you TRAIN on hard cases'],
 ['Kazakh short-text study (2026); Janga and Zhan (2026)','Short texts get more false alarms; per-length calibration fixes it','We find hard negatives act like built-in short-text recalibration'],
 ['RAiDAR (ICLR 2024); Learning to Rewrite (ACL 2025)','Assume an AI edits its own text least (English)','Fails in Bangla; 3x3 writer-by-rewriter test: only DeepSeek, polish matters more'],
 ['ARB (2026); Panickssery et al. (NeurIPS 2024)','Same-model rewriting only; LLMs recognise own outputs as judges','Full cross-model matrix in Bangla'],
 ['APT-Eval (Findings ACL 2025); Arabic study (2025)','Detectors over-flag lightly polished human text','In Bangla, polished text is not flagged (AUC about .50)'],
 ['Islam et al. (ICCIT 2025)','Bangla AI paraphrases, random split, about 91%','Held-out AI, paraphrase as an unseen shift'],
 ['BanglaMGT-Bench (2026, under review); MahatirTusher model (2026)','Bangla leave-one-generator-out already exists','So the protocol is not new; our new part is the paraphrase gap, 13 detectors and the recipe'],
 ['Rupa and Roy (Data in Brief 2026)','4,008 Bangla human/rewritten pairs, only a length baseline','Trained detectors; used as an outside check (supervisor permission needed)']])
P('Citation fixes found: Learning to Rewrite is ACL 2025 (not only arXiv); DAMAGE is GenAIDetect 2025; Tasnim and Khondoker (QPAIN 2026) seem to use English data, so do not cite it as Bangla work.',i=True)

H1('9. Keep, shorten or cut')
T([['Decision','Item'],
 ['KEEP','Track A: normal test and paraphrase test (Section 3)'],
 ['KEEP','Lead claim: recipe raises paraphrase F1 and AUC on all 10 models (Section 1, Figure A)'],
 ['KEEP','False-alarm cost and the hard-negative fix, with the honest "3 of 10 below plain" (5.3 to 5.6)'],
 ['KEEP','RAiDAR negative result and the cross-rewriter test (Section 4)'],
 ['KEEP','Data and split audit (Section 6)'],
 ['KEEP','Two-sided test (5.7), with its caveats'],
 ['ONE LINE','Caught at 5% false alarms (5.9): oracle, upper bound, "256 tokens"'],
 ['ONE LINE','Which paraphraser and how many (5.8, one seed); grapheme CNN'],
 ['ONE LINE','BanglaBERT D (contrastive): AUC lower than B'],
 ['ONE LINE','kNN memory, middle model, usage rules: no help'],
 ['ONE LINE','Outside dataset (5.10): negative, supervisor permission needed'],
 ['CUT','"BanglaBERT wins on both sides" as a headline (depends on the baseline seed)'],
 ['CUT','Gemini zero-shot judge; teacher model, fusion, cascade, attacks, pilots, k-shot, epoch study (old v3 data)'],
 ['CUT','Rewrite pilots with Qwen, Gemma and OpenRouter; conference LoRA-vs-full notebooks']],colorcol=0)

H1('10. Limitations')
T([['Limitation','What it means'],
 ['One paraphraser in the test set (ChatGPT)','The lead claim is shown on ChatGPT paraphrases. No unseen paraphraser was used as a held-out test attack.'],
 ['One seed for most recipe runs','Transformers, classical models, ablation, two-sided and outside tests: seed 42. CNN and BanglaBERT A/B/D: 3 seeds. One fold split (seed 42).'],
 ['No real operating point on the paraphrase set','Only the 0.5 threshold and the oracle 5% threshold.'],
 ['Short texts','90% of the paraphrase set is under 100 words. Part of the gap is length, not paraphrasing.'],
 ['False alarms still high','21% to 55% of paraphrase-set humans flagged after the recipe; below plain on only 3 of 10 models.'],
 ['Data sources','Two news sources, older human texts; 1,280 Unknown-generator AI rows; Grok sibling models.'],
 ['No saved fold models','Only one BanglaBERT model (Grok-4 Fast fold, seed 42) and the demo CNN were kept.'],
 ['Outside data','The recipe did not transfer (CNN only); the data was withdrawn by its authors.'],
 ['Cross-rewriter test','3 AIs, about 350-letter texts, free chats, one run; 81 DeepSeek copies dropped.'],
 ['Two-sided test','Texts about 35 words, AIs seen in training, one seed.'],
 ['Not confirmed','That the text normaliser ran in the Track A Colab run (notebook saved without outputs).']])

H1('11. What went wrong, and what would have fixed it')
P('This section is for the defence and for the next project. Each point says what cost time and what would have prevented it.')
T([['What went wrong','Effect','What would have fixed it'],
 ['About 50 experiments without a shared question list','Most time went into understanding and cutting them','Write the three questions first and only run experiments that answer one'],
 ['Rewriting (RAiDAR) built before checking if AIs recognise their own text','Weeks on a method that does not work','A 50-text pilot with two AIs before building the full pipeline'],
 ['Old (v3) and new (v4) data mixed in results','Had to re-check numbers and labels','One data version, frozen before any experiment'],
 ['Cross-rewriter started small (100, then 200) and DeepSeek copied texts','Three rounds of extra data; the Gemini answer came only at 300 topics','Target 300 to 500 texts and 3 AIs up front, and check for copies while the data comes in'],
 ['Paraphrase test from one AI, and Gemini also made hard cases','The lead claim is shown on ChatGPT paraphrases only','Hold out one paraphraser from hard-case generation and use it as a second test set'],
 ['Hard cases checked for catching more AI, not for false alarms','False-alarm cost found late','Always report false alarms next to caught AI, from the first run'],
 ['One seed for the final recipe runs','Small differences cannot be called robust','Plan 3 seeds for the final comparison from the start'],
 ['Numbers on different bases (seed 42, 3-seed mean, one fold) in the same sentences','Confusing claims, found only in the audit','Tag every number with its basis in the results file'],
 ['Fold models not saved; check scripts read temporary files','Some analyses cannot be rerun from the package','Save predictions and small models to shared storage after every run'],
 ['Many runs chosen by Claude and by the team separately','Duplicated and sometimes contradictory results','One shared results file, one owner for each number']])

H1('12. Files')
T([['What','Where'],
 ['Final audit report (this doc is built on it)','/mnt/project-files/final-audit/Thesis_final_audit_and_novelty.md (+ notes/)'],
 ['Clean code and results (zip)','/mnt/project-files/final-package/Thesis_code_and_results.zip'],
 ['Limitation checks (paired tests, threshold check, length check)','/mnt/project-files/trackb-v4/limitations/'],
 ['Track A saved predictions','/mnt/project-files/track-a-v4/results/pred_v4.pkl'],
 ['Transformers with hard cases and hard negatives (Kaggle)','/mnt/project-files/trackb-v4/hardcases-colab/results/kaggle/'],
 ['Classical models with hard cases (predictions)','/mnt/project-files/trackb-v4/hardcases-colab/results/classical_state_v4_hardcases.pkl'],
 ['Earlier explanation docs','Replaced by this document. v5 to v8 stay in trackb-v4/ for reference only.']])

H1('13. Status')
T([['Item','Status'],
 ['Track A benchmark (13 models, 187 runs)','DONE'],
 ['RAiDAR negative result, cross-rewriter (3 AIs, 300 topics)','DONE'],
 ['Hard cases and hard negatives on 10 model types','DONE'],
 ['Significance tests, limitation checks, two-sided test','DONE'],
 ['Final audit and literature check; lead claim chosen','DONE 7 Dec'],
 ['Report and slides','After the go-ahead, built once']],colorcol=None)

H1('14. Source of every number')
P('Lead claim: final-audit/notes/results_claim_strength.md (recomputed from state_v4_hardcases.pkl, classical_state_v4_hardcases.pkl and pred_v4.pkl); hardcases-colab/results/kaggle/summary_seed42_all_folds.csv and paired_tests_transformers_vs_trackA.csv; limitations/significance_paired_bootstrap.csv and significance_classical_plain.csv. Threshold check: limitations/hn_vs_threshold.csv, kaggle/hn_vs_threshold_transformers.csv. Short-text cost: limitations/normal_test_by_length.csv, kaggle/short_ai_recall_transformers.csv. Cross-rewriter: cross-rewriter/results/distances_3ai.csv, self_recognition_normalised.csv, final-audit/notes/cross_rewriter_order_check.md. RAiDAR: limitations/raidar_on_v4_check.txt. Two-sided test: limitations/two_sided/. CNN: cnn-local/. Track A: track-a-v4/results/results_v4.csv, table4_paraphrase.csv, pred_v4.pkl. Data audit and literature: final-audit/notes/data_splits_code_audit.md and novelty_literature.md.')
P('Old wording to avoid: ".39 to .66", "137 runs" for the whole benchmark, "every gain p < .001", "BanglaBERT wins on both sides" as a headline, "a student cannot fool it", "beats all models", "works on any AI". Use the claims in Section 1.',i=True)

d.save('/mnt/project-files/trackb-v4/Thesis_FINAL_notes_v9.docx'); print('saved')
