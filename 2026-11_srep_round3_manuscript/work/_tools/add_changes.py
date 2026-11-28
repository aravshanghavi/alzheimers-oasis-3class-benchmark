"""Second batch of changes, driven by the grounding audit (G), scientific review (S) and editorial review (R).
Appends to _audit/changes.json (after re-running build_changes.py) and checks uniqueness and overlap."""
import json, os
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(W, '_audit', 'changes.json')
C = json.load(open(P, encoding='utf-8'))
C = [c for c in C if c['id'] != 'E25d']
byid = {c['id']: c for c in C}

# revisions of first-batch changes
byid['E06']['after'] = r"The effect has been well quantified. Yagis et al.~\cite{yagis2021leakage} constructed subject-level and slice-level partitions of OASIS and ADNI and reported accuracy inflation of approximately $30$ and $29$ percentage points, respectively. With randomly permuted labels, slice-level splitting still reached an accuracy of about $96\%$, against about $50\%$ under a subject-level split."
byid['E06']['class'] = 'science-proposal'
byid['E06']['why'] += '; Introduction now agrees with Related Work and the spec literature check that the 96% was on permuted labels (editorial and scientific reviews)'
byid['E19']['after'] = r"This study starts where those studies stop. It treats participant-level splitting as a precondition and asks what the accuracy that remains is made of."
byid['E19']['why'] = "closing paragraph said subject-level splitting is 'the core problem', contradicting the preceding paragraph (editorial review M2/R13)"
byid['E21']['after'] = r"FA-FL is compared against six other imbalance-aware loss functions: WCE, FL \cite{lin2017focal}, label-distribution-aware margin loss (LDAM) \cite{cao2019learning}, class-balanced loss (CB) \cite{cui2019classbalanced}, and two further FL configurations with $\gamma=1.37$ and $\gamma=2.0$ as mechanism and fairness controls."

def ch(i, before, after, cls, codes, why):
    C.append({"id": i, "before": before, "after": after, "class": cls, "codes": codes, "why": why})

# ---------------- G: grounding audit and scientific review (integrity narrowing) ----------------
ch("G01", r"""Alzheimer's disease classifiers trained on OASIS-1 MRI often report accuracies above $95\%$, many from image-level splits that place one brain in training and testing. Removing that leakage is necessary but not sufficient, because remaining accuracy can reflect who is in the cohort rather than what the model learned. This study builds and validates a participant-level test for that question. Each classifier is scored against a constant predictor, metadata regressions and the same pipeline retrained on permuted labels, across regenerated partitions. Seven imbalance-aware objectives, including the proposed Frequency-Adaptive Focal Loss (FA-FL), were tested in 347 participants and in 166 participants aged 60 or over with a Clinical Dementia Rating. The test placed all 19 permuted-label pipelines below the constant and metadata floors, and traced the full cohort's accuracy to the $52.2\%$ of participants under 60 or never assessed. Accuracy did not clear the constant floor for any objective on the published partition or with a second architecture, nor in 39 of 45 objective-partition pairs on regenerated partitions. Every objective except LDAM exceeded the permuted-label null on macro-F1, but four metadata variables matched the networks.""",
   r"""Alzheimer's disease classifiers trained on OASIS-1 MRI slices often report accuracies above $95\%$, many from image-level splits that place one brain in training and testing. Removing that leakage is necessary but not sufficient: remaining accuracy can reflect cohort composition rather than learning. This study builds a participant-level test and checks it against known answers. Classifiers are scored against a constant predictor, metadata regressions and a retrained permuted-label pipeline, with the accuracy comparison repeated on regenerated partitions. Seven imbalance-aware objectives, including the proposed Frequency-Adaptive Focal Loss (FA-FL), were tested in 347 participants, and nine in 166 participants aged 60 or over with a Clinical Dementia Rating. All 19 permuted-label pipelines fell below the constant and metadata floors, and the full cohort's high accuracy was traced to the $52.2\%$ of participants under 60 or never assessed. Accuracy did not clear the constant floor for any objective on the published partition or with a second architecture, nor in 39 of 45 objective-partition pairs on regenerated partitions. Every objective except LDAM exceeded all permuted-label replicates on macro-F1, but four metadata variables matched the networks.""",
   "science-proposal", ["integrity", "scope"],
   "only the accuracy comparison was repeated on regenerated partitions; the null is one (WCE) pipeline, not each objective's own; known-answer checks establish specificity, so 'checks it against known answers' instead of 'validates'; '39 of 45' counts nine arms, so the nine are named; 'exceeded all replicates' states what was tested (grounding audit; scientific review 3, 4, 7). 198 words.")
ch("G02", r"a constant majority-class predictor, the same pipeline retrained on permuted labels, and cross-validated logistic regressions",
   r"a constant majority-class predictor, the weighted cross-entropy pipeline retrained on permuted labels, and cross-validated logistic regressions",
   "science-proposal", ["scope"], "the null is the WCE pipeline for every objective (Methods, Additional Experiments item 3)")
ch("G03", r"All analyses are repeated on the 166 participants who were CDR-assessed and aged 60 or over, a cohort from which every participant without a clinically assigned label is removed.",
   r"The main analyses are repeated on the 166 participants who were CDR-assessed and aged 60 or over (the restricted cohort), a cohort from which every participant without a clinically assigned label, and every participant under 60, is removed.",
   "science-proposal", ["scope", "definition"], "leakage and 2.5D ablations are full-cohort only; restriction also removes 34 assessed participants under 60 (Table cohort: 119 recorded, 85 retained); term defined at first use")
ch("G04", r"Second, against the main ways its verdict could be wrong: on the restricted cohort, the evaluation was repeated on five regenerated participant-level partitions,",
   r"Second, against the main ways its verdict could be wrong: on the restricted cohort, every objective was retrained and scored against the constant predictor on five regenerated participant-level partitions (newly drawn splits, beside the fixed published partition used for all primary results),",
   "science-proposal", ["scope", "definition"], "metadata floor and null were not repeated on regenerated partitions; 'published partition' and 'regenerated partitions' defined at first use")
ch("G05", r"so the test does not mistake a model that learned nothing for one that learned something.",
   r"so neither of those floors mistook any of these known-negative pipelines for a model that had learned something.",
   "science-proposal", ["integrity"], "generalised from 19 runs of one pipeline to 'the test'; restated as what was observed (grounding audit 2)")
ch("G06", r"FA-FL gives the best-calibrated image-level probabilities (expected calibration error $0.0284$,",
   r"FA-FL has the lowest image-level expected calibration error ($0.0284$,",
   "emphasis", ["D14"], "'best' (house style); same ranking, stated as the measured quantity")
ch("G07", r"and FA-FL behaves as focal loss at a similar fixed exponent.",
   r"and FA-FL could not be distinguished from focal loss at a similar fixed exponent.",
   "science-proposal", ["integrity"], "non-significance stated as equivalence")
ch("G08", r"Redrawing which participants are held out moved each objective's accuracy",
   r"On the restricted cohort, redrawing which participants are held out moved each objective's accuracy",
   "science-proposal", ["scope"], "regenerated partitions are restricted-cohort only")
ch("G09", r"The test described here makes that visible for any published OASIS-1 result, and the code",
   r"The test described here can make that visible for any OASIS-1 result whose participant identifiers and predictions are available, and the code",
   "science-proposal", ["scope"], "the test needs participant identifiers and per-participant predictions; 'published' collided with 'published partition'")
ch("G10", r"Every analysis is reported for the full cohort and for the restricted cohort of 166",
   r"The main analyses are reported for the full cohort and for the restricted cohort of 166",
   "science-proposal", ["scope"], "several analyses are single-cohort")
ch("G11", r"No objective's three-class accuracy was distinguishable from that of a constant predictor",
   r"On the published partition, no objective's three-class accuracy was distinguishable from that of a constant predictor",
   "science-proposal", ["scope"], "the regenerated partitions give 6 exceptions; partition named")
ch("G12", r"Identical predictions therefore support opposite conclusions depending on the unit.",
   r"Identical predictions therefore fall on opposite sides of the constant predictor depending on the unit.",
   "science-proposal", ["integrity"], "only point estimates flip; the participant-level difference is not detectable")
ch("G13", r"Against the same pipeline retrained on permuted labels (19 replicates, 95 runs),",
   r"Against the weighted cross-entropy pipeline retrained on permuted labels (19 replicates, 95 runs),",
   "science-proposal", ["scope"], "null is the WCE pipeline")
ch("G14", r"With the five replicates used previously, the same arms had appeared",
   r"With only the first five replicates, the same arms had appeared",
   "editorial", ["history"], "revision history in the text; seeds 1 to 5 reproduce the earlier five-replicate values (E14)")
ch("G15", r"Each objective is compared with the same pipeline retrained on permuted labels: 19 replicates",
   r"Each objective is compared with the weighted cross-entropy pipeline retrained on permuted labels: 19 replicates",
   "science-proposal", ["scope"], "null is the WCE pipeline")
ch("G16", r"so neither floor mistook a model that learned nothing for one that learned something. The full cohort contains a known confound: the 181 participants under 60 or never assessed are all labelled CDR~0, 147 of them without any clinical assessment. A test that works should find the full cohort's accuracy concentrated in these participants, and it did (Section~\ref{sec:composition}).",
   r"so neither floor mistook a model that learned nothing for one that learned something. These checks establish specificity, not sensitivity: on the full cohort, the metadata regressions, which carry signal on macro-F1 and macro AUROC, reached accuracies of $76.66\%$ (age, sex, eTIV and nWBV) and $77.52\%$ (nWBV alone) against $76.66\%$ for the constant predictor (Table~\ref{tab:main_results}), so the accuracy floor is hard to clear even for informative models. The full cohort contains a known confound: the 181 participants under 60 or never assessed are all labeled CDR~0, 147 of them without any clinical assessment. As expected from this confound, the test located the full cohort's accuracy largely in these participants (Section~\ref{sec:composition}).",
   "science-proposal", ["integrity"], "known-answer checks only test specificity; floor sensitivity disclosed from existing Table main_results values; 'a test that works ... and it did' presented a pre-existing rescoring as validation (scientific review 3; grounding audit 2). Supersedes E25d.")
ch("G17", r"The main negative result held: accuracy exceeded",
   r"The main negative result largely held: accuracy exceeded",
   "science-proposal", ["integrity"], "6 exceptions")
ch("G18", r"where weighted cross-entropy ranked above six of the other eight objectives on all five partitions.",
   r"where weighted cross-entropy ranked above six of the other eight objectives on all five partitions, although no corrected resampled $t$-test gave $p < 0.05$.",
   "science-proposal", ["integrity"], "E8: no Nadeau and Bengio p below 0.05")
ch("G19", r"Partition variation was therefore the larger source in this study, without",
   r"Partition variation was therefore the larger source in this study by point estimate, without",
   "science-proposal", ["integrity"], "ratio intervals include 1")
ch("G20", r"the regenerated partitions above separate it. Per-fold",
   r"the regenerated partitions above separate it on the restricted cohort. Per-fold",
   "science-proposal", ["scope"], "regenerated partitions are restricted-cohort only")
ch("G21", r"this shows that the protocol's conclusions do not depend on the backbone; it does not show which backbone is better.",
   r"this shows that the accuracy verdict against the constant predictor did not change with a second backbone; it does not show which backbone is better.",
   "science-proposal", ["integrity"], "one untuned extra backbone cannot show independence (all three reviews)")
ch("G22", r"Signal is weakest for CDR~0.5, where 91.1\% of misclassified participants were assigned CDR~0.",
   r"Errors concentrate at CDR~0.5: in the full cohort, 91.1\% of misclassified CDR~0.5 participants were assigned CDR~0.",
   "science-proposal", ["scope"], "91.1% is a full-cohort error statistic; the 19-replicate null does not show CDR 0.5 as the weakest class (7 of 9 vs 6 of 9)")
ch("G23", r"disappeared at the participant level, after temperature scaling and under the per-fold estimator, and it could not be separated",
   r"disappeared at the participant level and after temperature scaling, its one restricted-cohort advantage disappeared under the per-fold estimator, and it could not be separated",
   "science-proposal", ["scope"], "per-fold estimator result is restricted-cohort")
ch("G24", r"As predicted before the restricted-cohort runs, it behaved as focal loss at its effective exponent",
   r"As predicted before the restricted-cohort runs, it could not be distinguished from focal loss at its effective exponent",
   "science-proposal", ["integrity"], "non-significance stated as equivalence")
ch("G25", r"A protocol that rejects the method it was built to test is not tuned to flatter it.",
   r"A test that rejects the method its own authors proposed is not tuned to flatter it.",
   "editorial", ["consistency"], "the test was not built to test FA-FL; 'test' used for the contribution throughout")
ch("G26", r"showed that 6 of 45 objective-partition pairs did exceed the constant predictor",
   r"showed that 6 of 45 objective-partition pairs exceeded the constant predictor at nominal, uncorrected intervals",
   "science-proposal", ["integrity"], "intervals are nominal")
ch("G27", r"and the metadata and calibration comparisons on the published partition only.",
   r"and the metadata, calibration and retrained-null comparisons on the published partition only; the retrained null uses the weighted cross-entropy pipeline for every objective.",
   "science-proposal", ["limitation"], "null scope missing from Limitations (grounding audit; scientific review 4)")
ch("G28", r"and showed that its verdicts survive regenerated partitions, initialization seeds, a second architecture and a larger permuted-label null.",
   r"and showed that its accuracy verdict largely held across regenerated partitions, initialization seeds for two objectives and a second architecture, while a larger permuted-label null narrowed one of its earlier claims.",
   "science-proposal", ["integrity"], "6 exceptions; seeds for two objectives; the larger null weakened the CDR >= 1 claim")
ch("G29", r"the test could not tell seven imbalance objectives apart in accuracy",
   r"the test could not tell the imbalance objectives (seven, and nine arms on the restricted cohort) apart in accuracy",
   "science-proposal", ["counts"], "39 of 45 counts nine arms")
ch("G30", r"a single brain-volume measure ranked participants as well as the best of them.",
   r"a single brain-volume measure ranked participants as well as any of them.",
   "editorial", ["house style"], "'best'")
ch("G31", r"but no more than routine data already hold,",
   r"but not detectably more than routine data already hold,",
   "science-proposal", ["integrity"], "non-significance")
ch("G32", r"and its controls showed ordinary focal loss.",
   r"and it could not be distinguished from ordinary focal loss at a similar exponent.",
   "science-proposal", ["integrity"], "garbled clause; non-significance")
ch("G33", r"High accuracy on OASIS-1 depends on cohort composition, the partitioning strategy, the unit of evaluation and which participants happen to be held out.",
   r"On this OASIS-1 derivative, high accuracy depends on cohort composition, the unit of evaluation and which participants happen to be held out, and prior work shows that image-level splitting inflates it further.",
   "science-proposal", ["scope"], "partitioning-strategy effect comes from prior work; this study's session-level leakage effect was -0.01 points")
ch("G34", r"ranked participants at least as well as the best network (macro AUROC",
   r"ranked participants at least as well as any network (macro AUROC",
   "editorial", ["house style"], "'best'")
ch("G35", r"All of them are obvious under participant-level evaluation with floors,",
   r"All of them are apparent under participant-level evaluation with floors,",
   "emphasis", ["D14"], "'obvious'")
ch("G36", r"Most of the accuracy is borrowed from the cohort.",
   r"Much of the accuracy is borrowed from the cohort.",
   "science-proposal", ["integrity"], "restricted accuracy is about 56% against about 79%; 'most' overstates")
ch("G37", r"cannot be scored per participant at all, because only two participants carry CDR~2.",
   r"cannot be evaluated per participant, because only two participants carry CDR~2.",
   "emphasis", ["D14"], "'at all' overstated; Section 3.1.1 wording")

# ---------------- R: editorial review ----------------
ch("R01", r"thus establishing MRI-derived biomarkers as the cornerstone of pre-symptomatic diagnosis\cite{dubois2016preclinical}.",
   r"which makes MRI-derived biomarkers central to pre-symptomatic diagnosis~\cite{dubois2016preclinical}.",
   "emphasis", ["D14"], "stock 'cornerstone'; missing tie before cite")
ch("R02", r"which ensures a valid evaluation framework without the risks of data leakage by keeping every image",
   r"which prevents data leakage by keeping every image", "editorial", ["D14"], "'ensures a valid framework' overclaims")
ch("R03", r"The natural question then arises: is this a limitation introduced by the Kaggle derivative, or is it reflected in the original OASIS-1 dataset as well?",
   r"This raises the question of whether the limitation comes from the Kaggle derivative or from OASIS-1 itself.", "editorial", ["stock"], "stock rhetorical question")
ch("R04", r"cannot be removed by returning to the original release's source;", r"cannot be removed by returning to the original release;", "editorial", ["D12"], "redundant")
ch("R05", r"It follows from the fact that any four-class result", r"It follows that any four-class result", "editorial", ["grammar"], "inverted logic")
ch("R06", r"into a single and denser \"Demented\" category.".replace('\\"', '"'), r'into a single "Demented" category.', "editorial", ["D10"], "'denser' unclear")
ch("R07", r"The imbalance is not only demographic. 147 of the 266 CDR 0 participants have no recorded CDR,",
   r"The imbalance is not only demographic. Of the 266 CDR 0 participants, 147 have no recorded CDR,", "editorial", ["style"], "sentence began with a numeral")
ch("R08", r"To verify that these transformations do not introduce anatomical artifacts, the effect of each augmentation stage is illustrated in Figure~\ref{fig:augmentation_panel_demented} for an image of the \"Demented\" class. This confirmed that each step yields a visually plausible variant of the original image.".replace('\\"', '"'),
   r'To illustrate that these transformations do not introduce obvious anatomical artifacts, the effect of each augmentation stage is shown in Figure~\ref{fig:augmentation_panel_demented} for an image of the "Demented" class; each step yields a visually plausible variant of the original image.',
   "editorial", ["D14"], "one image cannot verify or confirm")
ch("R09", r"The process shows that each transformation, including the critical Color Jitter step, preserves anatomical plausibility.",
   r"In this example, each transformation, including the intensity jitter step, leaves the anatomy visually plausible.", "editorial", ["D14"], "overclaim from one example; stock 'critical'")
ch("R10", r"(CDR $\geq 1$) . WCE solves for class imbalance", r"(CDR $\geq 1$). WCE addresses class imbalance", "editorial", ["style"], "stray space; 'solves' overstates")
ch("R11", r"which normalizes the focusing intensity across all classes:", r"which applies the same focusing intensity to every class:", "editorial", ["D10"], "wrong verb")
ch("R12", r"further intensifies that focus (\textit{adaptive intensity}).", r"further intensifies that focus.", "editorial", ["D12"], "coinage never used again")
ch("R13", r"The focal controls form a ladder of fixed components", r"The focal controls form a ladder of fixed exponents", "editorial", ["D10"], "wrong noun")
ch("R14", r"due to structural rather than empirical grounds and was not further fine-tuned.", r"on structural rather than empirical grounds and was not tuned further.", "editorial", ["grammar"], "idiom")
ch("R15", r"(50 runs), and, as before, on fold 0 of the full cohort", r"(50 runs), and on fold 0 of the full cohort", "editorial", ["history"], "revision history")
ch("R16", r"The code used for the new experiments reproduced the published runs exactly",
   r"The code used for the regenerated-partition, seed and architecture experiments reproduced the primary runs exactly", "editorial", ["history"], "revision history; 'published runs' collided with 'published partition'")
ch("R17", r"To measure the effect of the grouping error in the original submission, FA-FL",
   r"To measure the effect of grouping by imaging session, FA-FL", "editorial", ["history"], "revision history")
ch("R18", r"The null was extended from five to 19 permutation seeds, each run on all five folds ($95$ runs).",
   r"The null comprised 19 permutation seeds, each run on all five folds ($95$ runs); results for the first five seeds alone are also reported to show the effect of null size.",
   "editorial", ["history"], "revision history; R3 reports the first-five values")
ch("R19", r"Five further experiments were carried out with the same exact training configuration.",
   r"Five further experiments were carried out with the same training configuration, except where stated.", "editorial", ["precision"], "ResNet-50 and 2.5D change the configuration")
ch("R20", r"cross-validated multinomial logistic regressions on age, sex, eTIV and nWBV, on nWBV alone,",
   r"cross-validated multinomial logistic regressions on age, sex, estimated total intracranial volume (eTIV) and normalized whole-brain volume (nWBV), on nWBV alone,", "editorial", ["abbr"], "abbreviations defined in running text")
ch("R21", r"Re-scoring with CDR~0.5 merged", r"Rescoring with CDR~0.5 merged", "editorial", ["consistency"], "spelling")
ch("R22", r"As a post-hoc sensitivity analysis, re-scoring the restricted-cohort", r"As a post-hoc sensitivity analysis, rescoring the restricted-cohort", "editorial", ["consistency"], "spelling")
ch("R23", r"Table \ref{tab:main_results} reports participant-level performance for the seven objectives and the other reference models.",
   r"Table~\ref{tab:main_results} reports participant-level performance for the seven objectives and the reference models.", "editorial", ["style"], "tie; 'other'")
ch("R24", r"quadratic-weighted kappa (QWK) and macro AUROC. These", r"quadratic-weighted kappa (QWK) and the macro-averaged area under the receiver operating characteristic curve (macro AUROC). These", "editorial", ["abbr"], "AUROC never expanded")
ch("R25", r"The most direct example of this discrepancy is LDAM. It shows how far accuracy can mislead.", r"LDAM shows how far accuracy can mislead.", "editorial", ["D9"], "'this discrepancy' had no antecedent")
ch("R26", r"($= 0.515$ full, $= 0.518$ restricted)", r"($0.515$ full, $0.518$ restricted)", "editorial", ["style"], "stray '='")
ch("R27", r"($-0.111$ [$-0.216$, $-0.002$])(Figure~\ref{fig:floors}b, d)", r"($-0.111$ [$-0.216$, $-0.002$]; Figure~\ref{fig:floors}b, d)", "editorial", ["style"], "missing separator")
ch("R28", r"Demographics alone did not suffice:", r"Age and sex alone did not match the networks:", "editorial", ["D10"], "'suffice' for what")
ch("R29", r"The spread between objectives is smaller than the width of any single interval (Figure~\ref{fig:curves}b),",
   r"In average precision, every objective's interval overlaps every other's in all three classes (Figure~\ref{fig:curves}b),", "science-proposal", ["citation"], "panel b shows average-precision intervals, not AUROC intervals; statement taken from the figure caption")
ch("R30", r"The gamma-control experiments further constrain", r"The focal-exponent controls further constrain", "editorial", ["style"], "symbol name in prose")
ch("R31", r"and matched $\gamma = 2.0$, $2.69$ and $3.0$ on ECE and macro-F1.",
   r"and could not be distinguished from $\gamma = 2.0$, $2.69$ and $3.0$ on ECE (Figure~\ref{fig:gamma_ladder}) or macro-F1.", "science-proposal", ["integrity", "citation"], "non-significance as equivalence; figure reference moved to the ECE result it shows")
ch("R32", r"against $9$ of $23$ for focal loss at $\gamma = 2.0$ and $3.0$ (Figure~\ref{fig:gamma_ladder}).",
   r"against $9$ of $23$ for focal loss at $\gamma = 2.0$ and $3.0$ (Table~\ref{tab:architecture}, EfficientNet-B0).", "editorial", ["citation"], "gamma-ladder figure shows ECE only; counts are in tab:architecture")
ch("R33", r"The protocol was applied to FA-FL with the same force as to the established objectives, and FA-FL did not survive it.",
   r"FA-FL was held to the same test as the established objectives, and did not pass it.", "editorial", ["consistency"], "'test' for the contribution; vague 'force'")
ch("R34", r"On the restricted cohort, the Mini-Mental State Examination (MMSE) alone reached", r"On the restricted cohort, the MMSE alone reached", "editorial", ["abbr"], "MMSE defined in Results")
ch("R35", r"including a constant majority-class predictor, the same pipeline built on permuted labels,", r"including a constant majority-class predictor, the training pipeline rebuilt on permuted labels,", "editorial", ["consistency"], "'the same pipeline' before any pipeline is introduced")

json.dump(C, open(P, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
src = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()
spans = []
bad = 0
for c in C:
    n = src.count(c['before'])
    if n != 1:
        print('NOT UNIQUE/ABSENT', c['id'], n); bad += 1; continue
    i = src.index(c['before']); spans.append((i, i + len(c['before']), c['id']))
spans.sort()
for a, b in zip(spans, spans[1:]):
    if b[0] < a[1]:
        print('OVERLAP', a[2], b[2]); bad += 1
print(len(C), 'changes;', bad, 'problems')
