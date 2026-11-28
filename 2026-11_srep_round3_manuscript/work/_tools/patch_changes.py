"""Salvage revisions after the blind audit (clarity_audit.json). Mutates _audit/changes.json; lists revised ids."""
import json, os
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(W, '_audit', 'changes.json')
C = json.load(open(P, encoding='utf-8'))
by = {c['id']: c for c in C}
rev = {}
def set_(i, after=None, before=None, note=''):
    if before is not None: by[i]['before'] = before
    if after is not None: by[i]['after'] = after
    by[i]['why'] += ' | salvage: ' + note
    rev[i] = note

set_('G09', after=r"The test described here can make that visible for other OASIS-1 results, and the code",
     note='auditor: identifiers and predictions suffice only for some checks; narrowed to "can make that visible for other OASIS-1 results"')
set_('G22', after=r"Most CDR~0.5 errors went to CDR~0: in the full cohort, 91.1\% of misclassified CDR~0.5 participants were assigned CDR~0.",
     note='auditor: "errors concentrate at CDR 0.5" holds by count only; restated as where CDR 0.5 errors go')
set_('R29', before=r"The spread between objectives is smaller than the width of any single interval (Figure~\ref{fig:curves}b), and normalized brain volume alone (0.883) sits at the top of that range.",
     after=r"In average precision, every objective's interval overlaps every other's in all three classes (Figure~\ref{fig:curves}b), and in macro AUROC normalized brain volume alone (0.883) sits at the top of the objectives' range.",
     note='auditor: "that range" pointed at the wrong quantity after the inserted clause')
set_('G29', after=r"the test could not tell the seven imbalance objectives, or the nine arms run on the restricted cohort, apart in accuracy",
     note='auditor: awkward parenthetical; the nine arms include a non-imbalance reference')
set_('G23', after=r"disappeared at the participant level and after temperature scaling; on the restricted cohort, its one significant advantage disappeared under the per-fold estimator; and FA-FL could not be separated",
     note='auditor: shifting subject made the final "it" ambiguous')
set_('G04', after=by['G04']['after'].replace('(newly drawn splits, beside the fixed', '(newly drawn splits, alongside the fixed'),
     note='auditor: "beside" for "alongside"')
set_('G01', after=by['G01']['after'].replace('were tested in 347 participants, and nine in 166 participants', 'were tested in 347 participants, and nine arms in 166 participants'),
     note='auditor: "nine" read as nine imbalance-aware objectives; "arms" includes the controls')
set_('R28', after=r"Age and sex alone scored lower:",
     note='auditor: "did not match" could read as a detected difference; point estimates only')
set_('E19', after=r"This study takes participant-level splitting as a precondition and asks what the accuracy that remains is made of.",
     note='auditor: "starts where those studies stop" too broad given Li et al.')
set_('G35', after=r"All of them are visible under participant-level evaluation with floors,",
     note='auditor: "apparent" ambiguous')
# R15 withheld: keeps "as before" so the fold-0 full-cohort seed runs are not presented as new
C = [c for c in C if c['id'] != 'R15']
json.dump(C, open(P, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
json.dump(rev, open(os.path.join(W, '_audit', 'salvage_ids.json'), 'w'), indent=1)
src = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()
print(len(C), 'changes; revised', list(rev), '; anchors ok:', all(src.count(c['before']) == 1 for c in C))
