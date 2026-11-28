"""Pass 3 (28 Nov 2026): Arav's decisions on the independent read of the Discussion. Each search string must match once."""
import json, os, re, sys
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(W, 'main.tex')
t = open(SRC, encoding='utf-8').read()
log = []


def pat(s):
    return r'\s+'.join(re.escape(w) for w in s.split())


def rep(cid, old, new):
    global t
    ms = list(re.finditer(pat(old), t))
    if len(ms) != 1:
        raise SystemExit('STOP %s: found %d times: %r' % (cid, len(ms), old[:80]))
    a, b = ms[0].span()
    t = t[:a] + new + t[b:]
    log.append({'item': cid, 'old': old, 'new': new})


rep('1', "The present results agree, and they add a second step.",
    "The present study starts where those findings end, by asking whether the accuracy that remains under participant-level partitioning exceeds appropriate reference floors.")
rep('2', "The unit of scoring then decides the verdict: the same predictions fall below the constant predictor when scored per image and above it when scored per participant.",
    "On the full cohort, the unit of scoring reversed the direction of each objective's difference from the constant predictor: the point estimates fell below it when scored per image and above it when scored per participant, although none of the participant-level differences was distinguishable from zero.")
rep('3', "Any OASIS-1 result reported without these checks remains open to the explanations shown here.",
    "Without these checks, accuracy reported on this OASIS-1 derivative remains open to the explanations shown here.")
rep('4', "Rerunning a seed reproduced every prediction exactly.",
    "Rerunning a seed reproduced every prediction exactly. None of the ten objective-seed runs exceeded the constant predictor in accuracy with a nominal $95\\%$ participant-bootstrap interval excluding zero (differences $+3.6$ to $+6.0$ points).")
rep('5', "and its frequency term moved training loss away from the rarest class, the class it was designed to protect.",
    "and under FA-FL the rarest class, the class it was designed to protect, received the smallest share of final-epoch training loss of any objective measured.")
rep('6a', "cannot be evaluated per participant at all, because only two participants carry CDR~2.",
    "cannot be evaluated reliably per participant, because only two participants carry CDR~2.")
rep('6b', "On OASIS-1, the four-class task cannot be evaluated per participant.",
    "On OASIS-1, the four-class task cannot be evaluated reliably per participant.")
rep('7', "Training on them did not detectably change what the models learned about the older participants.",
    "Training on them did not detectably change the models' image-level accuracy on the older participants.")
rep('8', "Image-level splits add leakage on top of both, placing slices of the same brain on both sides of the split.",
    "Image-level splits add a further inflation on top of both, documented in earlier studies rather than measured here: they place slices of the same brain on both sides of the split \\cite{yagis2021leakage}.")
rep('9', "Earlier work showed that image-level splitting inflates accuracy on OASIS \\cite{yagis2021leakage, young2025leakage, wen2020convolutional}.",
    "Earlier work showed that image-level splitting inflates accuracy on OASIS \\cite{yagis2021leakage} and across deep-learning studies of Alzheimer's disease more broadly \\cite{young2025leakage}, and that many published studies may be affected \\cite{wen2020convolutional}.")
rep('10', "The floors used here give these observations a common reference: they show how much of a leakage-free accuracy the cohort supplies before any model is trained.",
    "Computed on each study's own split, the three floors would give these results a common reference: the constant predictor shows the accuracy that cohort composition alone supplies, the metadata regression shows what routine variables supply, and the permuted-label pipeline shows what the same training reaches without informative labels.")
rep('11', "The match with normalized brain volume suggests, without showing, that the networks read global atrophy.",
    "Normalized brain volume alone reached a macro AUROC at or above that of every network on the full cohort, which is consistent with the networks reading global atrophy but does not show which anatomical features they use.")
rep('12', "Whether the atrophy signal is specific to Alzheimer's pathology",
    "Whether the networks' signal, whatever its anatomical basis, is specific to Alzheimer's pathology")
rep('13', "Most CDR~0.5 errors went to CDR~0, so the boundary between normal aging and very mild impairment is where the networks separate least.",
    "Most CDR~0.5 errors went to CDR~0. Because CDR~0 is both the adjacent stage and the largest class, this pattern is consistent with, but does not by itself show, a specific difficulty at the boundary between normal aging and very mild impairment.")
rep('14', "Neither bears on the composition and unit-of-scoring results, which concern the cohort and the scoring rather than the models.",
    "Neither would change the floors set by the constant predictor, which depend only on the cohort and the unit of scoring, but whether either would let the networks clear those floors was not tested.")
rep('hp', "Hyperparameters were carried over from an earlier session-level protocol and were not re-tuned.",
    "Hyperparameters were tuned on a validation fold of the same dataset under an earlier session-level protocol and were not re-tuned.")
if '--dry' in sys.argv:
    print('dry ok', len(log))
else:
    open(SRC, 'w', encoding='utf-8', newline='\n').write(t)
    json.dump(log, open(os.path.join(W, '_audit', 'pass3_apply_log.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('applied', len(log))
