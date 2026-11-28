"""For each paraphrase or number the letter states about the manuscript, find the supporting manuscript text."""
import os, re, sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tex = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()


def plain(t):
    t = re.sub(r'(?<!\\)%.*', '', t)
    t = re.sub(r'\s*\\cite\{[^}]*\}', ' [CITE]', t)
    t = t.replace('{,}', ',').replace('\\%', '%').replace('~', ' ').replace('$', '').replace('\\geq', '≥').replace('\\pm', '±')
    t = re.sub(r'\\(?:textit|emph|textbf)\{([^}]*)\}', r'\1', t)
    return re.sub(r'\s+', ' ', t)


P = plain(tex)
checks = [
    ('Letter to editor / R1.1: "largely held"', r'accuracy verdict largely held'),
    ('Letter to editor: "39 of 45" on regenerated partitions', r'39 of 45'),
    ('Letter to editor: LDAM no longer separates', r'LDAM did not.{0,120}p = 0\.10'),
    ('R1.4 specificity clause (76.66% and 77.52% against 76.66%)', r'These checks establish specificity, not sensitivity: on the full cohort, the metadata regressions, which carry signal on macro-F1 and macro AUROC, reached accuracies of 76\.66% \(age, sex, eTIV and nWBV\) and 77\.52% \(nWBV alone\) against 76\.66% for the constant predictor'),
    ('R1.4 known-answer numbers 30.7 to 49.4 vs 51.2; 0.211 to 0.411 vs 0.518', r'30\.72% to 49\.40%, against 51\.20%.{0,200}0\.211.{0,30}0\.411'),
    ('R1.4 "weighted cross-entropy pipeline" retrained on permuted labels', r'weighted cross-entropy pipeline[^.]{0,80}permuted labels'),
    ('R1.4 19 replicates, 95 runs, floor 0.05', r'95 runs'),
    ('R1.4 2.5 to 3.3 null SDs; history 4.6 to 5.8', r'2\.5 to 3\.3.{0,300}4\.6 to 5\.8|4\.6 to 5\.8.{0,300}2\.5 to 3\.3'),
    ('R1.4 test-label permutation p <= 0.025, every objective and partition', r'0\.025'),
    ('R1.1 backbone: accuracy verdict did not change, not a comparison of backbones', r'accuracy verdict against the constant predictor did not change with a second backbone; it does not show which backbone is better'),
    ('R1.1 ResNet-50 differences -0.6 to +4.8, intervals containing zero', r'-0\.6.{0,20}\+?4\.8'),
    ('R1.1 ResNet-50 found 1 to 3 of 23 CDR>=1', r'1 to 3 of (the )?23'),
    ('R1.1 Related Work names Wen, Sifat, Li', r'Wen et al\..{0,3000}Sifat.{0,3000}Li et al\.'),
    ('R1.3 "did not differ detectably" (-0.95 to +2.37; 25.2 to 26.6)', r'did not differ detectably in image-level accuracy \(differences -0\.95 to \+2\.37 points across five objectives.{0,200}25\.2 to 26\.6 points'),
    ('R1.3 "without detectably changing the models\' accuracy"', r"without detectably changing the models' accuracy on the older"),
    ('R1.1/R1.4/Discussion: seeds vs constant, 0 of 10', r'None of the ten objective-seed runs exceeded the constant predictor'),
    ('R1.3 age-and-sex margin 0.089 to 0.218', r'0\.089.{0,20}0\.218'),
    ('R1.3 restricted cohort median ages 74 vs 77 and 78', r'74 \[|\b74\b.{0,200}\b77\b.{0,50}\b78\b'),
    ('R1.3 51.20% vs 54.82% to 58.43%', r'54\.82%.{0,20}58\.43%'),
    ('R1.3 nWBV AUROC consistent with global atrophy, features not shown', r'consistent with the networks reading global atrophy but does not show which anatomical features they use'),
    ('R1.5 three-slice: -0.13 [-0.97, 0.66], +0.014 [-0.006, 0.033]', r'-0\.13.{0,40}-0\.97.{0,10}0\.66.{0,40}\+0\.014.{0,10}-0\.006.{0,10}0\.033'),
    ('R2.1 Wang AHU cited with training-composition sentence', r'composition of the training data[^.]*\[CITE\]|training[- ]data composition[^.]*\[CITE\]'),
    ('R2.1 AHU numbers -4.0 to +0.6 (letter only; manuscript need not state)', r'-4\.0 to \+0\.6'),
    ('R2.1 variance ratio about 9, interval includes one', r'about 9|ratio[^.]{0,120}includes one|includes 1'),
    ('R2.1 6 of 45, five on one partition', r'6 of 45[^.]{0,120}five of them on one partition|five on one partition'),
    ('R2.1 Table 8 values: WCE 56.65 ± 4.25, 57.47 ± 3.20, 56.63 ± 1.04', r'56\.65 ± 4\.25.{0,400}57\.47 ± 3\.20.{0,800}56\.63 ± 1\.04'),
    ('R2.1 FA-FL seeds 56.14 ± 1.08; macro-F1 0.520 ± 0.017, 0.465 ± 0.019', r'56\.14 ± 1\.08'),
    ('R2.1 seed probe: head weights, dropout, order, augmentation; backbone same', r'what the seed controls: the starting weights of the classification head, the dropout masks, the order of training samples and the augmentation draws'),
    ('R2.1 rerun identical', r'identical predictions|bit-identical|identical'),
    ('R2.1 Alahmari cited only for non-repeatability', r'can also prevent repeated training from giving identical results \[CITE\]'),
    ('R1.2 HFCA cited in the initialization-seed paragraph', r'mean ± standard deviation over independent training runs, as in other image-analysis work \[CITE\]'),
    ('Editor: 3.13, 0.63, 0.56', r'3\.13 points.{0,80}0\.63.{0,40}0\.56'),
    ('Editor: published partition deterministic, no seed', r'deterministic'),
    ('Editor: p = 0.018 (0.0175 gone)', r'p = 0\.018 against a threshold of 0\.0167'),
    ('Editor: Code Availability section', r'\\subsection\{Code Availability\}'),
    ('Editor: Limitations state floor of the null, non-re-tuned architecture, regenerated partitions reuse participants', r'Hyperparameters were set once.{0,2000}Regenerated partitions and all-fold seed experiments'),
]
for name, pat in checks:
    m = re.search(pat, P if not pat.startswith('\\\\subsection') else tex)
    print('%s | %s | %s' % ('FOUND' if m else 'NOT FOUND', name, (P[max(0, m.start() - 40):m.end() + 40] if m and not pat.startswith('\\\\subsection') else '')[:330]))
