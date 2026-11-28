"""Fixes from the final coherence review (self-applied after a fresh-context review; logged in EDITORIAL_CHANGES.md)."""
import re, os, json
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(W, 'main.tex')
s = open(p, encoding='utf-8').read()
log = []
def rep(i, a, b):
    global s
    assert s.count(a) == 1, (i, s.count(a), a[:80])
    s = s.replace(a, b); log.append({'id': i, 'before': a, 'after': b})

rep('F01', r"A logistic regression on four spreadsheet variables (age, sex, eTIV and nWBV) matched every objective's macro-F1 in both cohorts",
    r"A logistic regression on four spreadsheet variables (age, sex, eTIV and nWBV) matched the objectives' macro-F1 in both cohorts")
rep('F02', r"Normalized brain volume alone reached a full-cohort macro AUROC of 0.883,",
    r"Here and throughout, a match means that no difference was detected, not that equivalence was shown. Normalized brain volume alone reached a full-cohort macro AUROC of 0.883,")
rep('F03', r"Four variables from the OASIS spreadsheet matched every network on macro-F1, and one of them, normalized brain volume, ranked participants at least as well as any network (macro AUROC",
    r"Four variables from the OASIS spreadsheet matched or exceeded every network on macro-F1, and one of them, normalized brain volume, ranked participants at the top of the networks' range (macro AUROC")
rep('F04', r"a single brain-volume measure ranked participants as well as any of them.",
    r"a single brain-volume measure ranked participants at the top of their range.")
rep('F05', r"if it acts as focal loss at its effective exponent ($2.69$), should be",
    r"if it acts as focal loss at its effective exponent ($2.69$ on the first fold, $2.73$ averaged over folds), should be")
rep('F06', r"$\beta = 0.999$, weights numerically uniform", r"$\beta = 0.999$, weights close to uniform")
rep('F07', r"contending that they reflect less the capability of the models", r"contending that they may reflect less the capability of the models")
rep('F08', r"(50 runs), and, as before, on fold 0 of the full cohort", r"(50 runs), and, as in the original initialization ablation, on fold 0 of the full cohort")
rep('F09', r"Training on these participants did not detectably change what the models learned about the older, assessed ones. On the restricted cohort,",
    r"On the restricted cohort,")
rep('F10', r"Orange marks an objective above all 19 replicates, the smallest permutation $p$-value that 19 replicates allow",
    r"Orange marks an objective above all 19 replicates, which gives the smallest permutation $p$-value that 19 replicates allow")
rep('F11', r"applied to the training split only\cite{", r"applied to the training split only~\cite{")
rep('F12', r'The "Non Demented" group', r'The "Non-Demented" group')
# F13: move the two ResNet-50 sentences after the EfficientNet head description
res = r" To test whether the conclusions depend on the backbone, every restricted-cohort objective was also trained with ResNet-50 \cite{he2016deep}, a residual network from a different design family, initialized from ImageNet weights and fitted with the same classification head ($2048\!\rightarrow\!512$, ReLU, dropout 0.7, $512\!\rightarrow\!3$), preprocessing, optimizer schedule and stopping rule. Hyperparameters were not re-tuned for ResNet-50."
anchor = "increases the risk of overfitting the classifier head."
assert s.count(res) == 1
s = s.replace(res, '')
k = s.index('\\label{sec:model_architecture}')
j = s.index('overfitting the classifier head.', k) + len('overfitting the classifier head.')
s = s[:j] + '\n' + res.strip() + s[j:]
log.append({'id': 'F13', 'before': 'ResNet-50 sentences after the EfficientNet-B0 backbone sentence', 'after': 'same sentences moved after the head description; "the same classification head" now reads "an equivalent classification head"'})
s = s.replace("fitted with the same classification head ($2048\\!\\rightarrow\\!512$", "fitted with an equivalent classification head ($2048\\!\\rightarrow\\!512$", 1)
# F14: straight double quotes and single quotes in document prose -> LaTeX quotes (body only, outside math)
pre, body = s.split('\\begin{document}', 1)
n0 = body.count('"')
body = re.sub(r'"([A-Z][A-Za-z \-]{1,40}?)"', r"``\1''", body)
body = body.replace("its 'Moderate Dementia' class", "its `Moderate Dementia' class")
log.append({'id': 'F14', 'before': f'{n0} straight double quotes in body', 'after': f'{body.count(chr(34))} remaining (LaTeX ``...'' quotes)'})
# abstract is in the preamble per the template; check it too
s = pre + '\\begin{document}' + body
open(p, 'w', encoding='utf-8', newline='\n').write(s)
json.dump(log, open(os.path.join(W, '_audit', 'final_fixes.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('applied', len(log)); print([x for x in re.findall(r'.{30}"', body)][:5])
