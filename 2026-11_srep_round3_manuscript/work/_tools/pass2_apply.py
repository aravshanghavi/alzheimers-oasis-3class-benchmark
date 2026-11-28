"""Pass 2: apply changes C1 to C18 (prompt of 28 Nov 2026) to work/main.tex and sample.bib.

Every search string must match exactly once (whitespace-normalized). Any miss or
duplicate raises and nothing is written. Log goes to _audit/pass2_apply_log.json.
"""
import json, os, re, sys

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(W, 'main.tex')
BIB = os.path.join(W, 'sample.bib')
t = open(SRC, encoding='utf-8').read()
bib = open(BIB, encoding='utf-8').read()
log = []


def pat(s):
    return r'\s+'.join(re.escape(w) for w in s.split())


def span_once(s, text=None):
    text = t if text is None else text
    ms = list(re.finditer(pat(s), text))
    if len(ms) != 1:
        raise SystemExit('STOP: search string found %d times: %r' % (len(ms), s[:90]))
    return ms[0].span()


def replace(cid, s, new):
    global t
    a, b = span_once(s)
    t = t[:a] + new + t[b:]
    log.append({'change': cid, 'search': s, 'action': 'replaced', 'found': 1})


def insert_after(cid, s, new):
    global t
    a, b = span_once(s)
    t = t[:b] + new + t[b:]
    log.append({'change': cid, 'search': s, 'action': 'inserted after', 'found': 1})


def insert_before(cid, s, new):
    global t
    a, b = span_once(s)
    t = t[:a] + new + t[a:]
    log.append({'change': cid, 'search': s, 'action': 'inserted before', 'found': 1})


def delete_paragraph(cid, start):
    """Delete the whole paragraph (up to the next blank line) that begins with `start`."""
    global t
    a, _ = span_once(start)
    if a != 0 and t[a - 1] != '\n':
        raise SystemExit('STOP: %s does not start a paragraph' % cid)
    m = re.compile(r'\n[ \t]*\n').search(t, a)
    b = m.end() if m else len(t)
    para = t[a:b]
    bad = re.findall(r'\\(?:ref|label|eqref|cref)\{[^}]*\}', para)
    t = t[:a] + t[b:]
    log.append({'change': cid, 'search': start, 'action': 'deleted paragraph',
                'found': 1, 'refs_or_labels_in_deleted_text': bad, 'words_deleted': len(para.split())})


# ---------------------------------------------------------------- C1
delete_paragraph('C1a', 'Each of the 19 pipelines retrained on shuffled labels fell below both the constant and the metadata floors, so neither of those floors mistook')
delete_paragraph('C1b', 'On OASIS-1, the evaluation decides the headline number more than the loss function does.')
# collapse any triple blank lines left behind
t = re.sub(r'\n{3,}(?=\\section\{Related)', '\n\n', t)
assert re.search(pat('and against a permuted-label null of 19 retrained replicates.') + r'\s*\n\s*\n\s*\\section', t), 'C1: Introduction does not end where expected'

# ---------------------------------------------------------------- C2
n0 = t.count('% TODO(ARAV): O12')
t = re.sub(r'^% TODO\(ARAV\): O12[^\n]*\n', '', t, flags=re.M)
log.append({'change': 'C2', 'search': '% TODO(ARAV): O12', 'action': 'deleted comment lines', 'found': n0})
assert n0 == 2
replace('C2', 'when the same data were split by subject.', 'when the same data were split by subject, on a single split with 53 test subjects.')
replace('C2', "reported modest discrimination between cognitively normal participants and those with Alzheimer's disease",
        "reported modest discrimination between cognitively normal participants and those with a CDR of 1 or more")

cells = {  # row start -> {column index: (expected old, new)}
    r'Wen et al.\ 2020 \cite{wen2020convolutional}': {0: (r'Wen et al.\ 2020 \cite{wen2020convolutional}', r'Wen et al.\ 2020 \cite{wen2020convolutional}\textsuperscript{a}'),
                                                      5: ('not reported', 'not reported (single split)')},
    r'Sifat et al.\ 2026 \cite{sifat2026subject}': {5: ('not reported', 'not reported (single split)'), 6: ('not verified', '2')},
    r'Li et al.\ 2026 \cite{li2026repeated}': {2: ('not reported', 'AUC tested against 0.5'),
                                               4: ('yes, AUC against chance', 'yes, permutation test against chance AUC'),
                                               6: ('several', '2')},
    r'Yagis et al.\ 2021 \cite{yagis2021leakage}': {5: ('not reported', 'yes (10 random subsamples, nested cross-validation)'), 6: ('not verified', '3')},
}
ta, tb = span_once(r'\label{tab:eval_designs}')
tend = t.index(r'\end{tabular}', tb)
for start, ch in cells.items():
    i = t.index(start, tb, tend)
    j = t.index('\\\\', i)
    row = [c.strip() for c in t[i:j].split(' & ')]
    assert len(row) == 7, row
    for k, (old, new) in ch.items():
        if row[k] != old:
            raise SystemExit('STOP C2: cell %s col %d reads %r, expected %r' % (start, k, row[k], old))
        row[k] = new
    t = t[:i] + ' & '.join(row) + ' ' + t[j:]
    tend = t.index(r'\end{tabular}', tb)
    log.append({'change': 'C2', 'search': start, 'action': 'table cells changed', 'cells': {str(k): v for k, v in ch.items()}})
t = t[:tend] + '\\end{tabular}\n\\par{\\footnotesize \\textsuperscript{a}Compared with a linear support vector machine on voxel features, a baseline model rather than a floor.}' + t[tend + len(r'\end{tabular}'):]
log.append({'change': 'C2', 'search': r'\end{tabular} of tab:eval_designs', 'action': 'footnote added'})

# ---------------------------------------------------------------- C3
replace('C3', r'Where several comparisons addressed one question, significance was judged against a Bonferroni-corrected threshold within that pre-specified family (for example, $0.05/6 = 0.0083$ for FA-FL against the six other objectives).',
        r'Comparisons were grouped into families declared before the analysis, and significance was judged against a Bonferroni-corrected threshold within each family. For expected calibration error, the families were FA-FL against the six other objectives on the full cohort ($0.05/6 = 0.0083$, declared separately at the image and participant levels), FA-FL against focal loss at $\gamma = 1.37$, $2.0$ and $3.0$ on the full cohort ($0.05/3 = 0.0167$), FA-FL against the three non-focal objectives on the restricted cohort ($0.0167$), and FA-FL against focal loss at $\gamma = 1.37$, $2.0$, $2.69$ and $3.0$ on the restricted cohort ($0.05/4 = 0.0125$). A comparison that belongs to two families, such as FA-FL against focal loss at $\gamma = 2.0$ on the full cohort, is judged against both thresholds. Analyses described as post hoc or descriptive report nominal intervals.')

# ---------------------------------------------------------------- C4
replace('C4', r"FA-FL's image-weighted effective exponent was approximately $1.90$ across full-cohort folds, close to the $\gamma = 2.0$ control. The comparison against that control did not reach significance ($p = 0.0175$ against a threshold of $0.0167$).",
        r"FA-FL's image-weighted effective exponent on the full cohort was approximately $1.90$ (averaged over folds), close to the $\gamma = 2.0$ control. Against that control the difference did not reach significance in its own family either ($p = 0.018$ against a threshold of $0.0167$).")

# ---------------------------------------------------------------- C5, C6
replace('C5', 'Before the restricted-cohort runs existed, the analysis changelog recorded the prediction that if FA-FL acts as focal loss at its effective exponent, it should be indistinguishable from the rungs nearest that exponent.',
        'Before the restricted-cohort models were trained, the expected result was set out: if FA-FL acts as focal loss at its effective exponent, it should be indistinguishable from the rungs nearest that exponent.')
replace('C6', 'The prediction recorded before the restricted-cohort runs was that FA-FL, if it acts as focal loss at its effective exponent',
        'The expected result, set out before the restricted-cohort models were trained, was that FA-FL, if it acts as focal loss at its effective exponent')

# ---------------------------------------------------------------- C7
replace('C7', "The ranking of objectives was close to random on accuracy (Kendall's $W = 0.27$)",
        "The ranking of objectives was close to random on accuracy (Kendall's $W = 0.27$, against about $0.20$ expected if the rankings were random)")

# ---------------------------------------------------------------- C8
replace('C8', r'raised every arm above the constant predictor, by $10.8$ to $14.5$ points (nominal $95\%$ intervals excluding zero, none surviving correction for eight comparisons).',
        r'raised all eight imbalance-aware arms above the constant predictor, by $10.8$ to $14.5$ points (nominal $95\%$ intervals excluding zero, none surviving Bonferroni correction for the eight comparisons; the reference without imbalance correction was not rescored).')

# ---------------------------------------------------------------- C9
replace('C9', 'Grouping by imaging session instead of participant placed 18 participants, all CDR~0 members of the OASIS-1 reliability subset, in both the training and test partitions of their fold.',
        'Grouping by imaging session instead of participant placed 18 of the 19 two-session participants, all CDR~0 members of the OASIS-1 reliability subset, in both the training and test partitions of their fold. The nineteenth shared its fold only through the validation subset, which selects checkpoints but does not train the model, and was analyzed with the controls.')

# ---------------------------------------------------------------- C10
replace('C10', 'A logistic regression on four spreadsheet variables (age, sex, eTIV and nWBV) matched',
        'A logistic regression on age, sex and two volumes that OASIS-1 measured from the original three-dimensional scans (eTIV and nWBV) matched')
replace('C10', 'Four spreadsheet variables matched the networks on macro-F1',
        'Age, sex and two brain volumes distributed with OASIS-1 matched the networks on macro-F1')

# ---------------------------------------------------------------- C11
replace('C11', 'Changing the seed therefore means retraining the whole pipeline from the same pretrained backbone, not reinitializing the backbone.',
        r'Changing the seed therefore means retraining the whole pipeline from the same pretrained backbone, not reinitializing the backbone. Results across seeds are reported as mean $\pm$ standard deviation over independent training runs, as in other image-analysis work \cite{song2026hfca}.')

# ---------------------------------------------------------------- C12
insert_before('C12', r'All experiments in this study were conducted on the OASIS-1 dataset  \cite{marcus2007oasis}',
              '% TODO(ARAV): confirm the consent and approval wording against Marcus et al. (2007), Methods. Delete this sentence and this comment if you decide not to include an ethics statement.\n'
              r'This study is a secondary analysis of de-identified data released publicly by OASIS-1, whose participants were enrolled with informed consent under the original study' "'" r's ethics approval \cite{marcus2007oasis}. No new data were collected.' '\n')

# ---------------------------------------------------------------- C13
replace('C13', r'\subsection{Data and Code Availability}', r'\subsection{Data Availability}')
insert_before('C13', '% TODO(ARAV): O2/OI-2, insert the DOI of the new Zenodo version.', '\\subsection{Code Availability}\n\n')
a, _ = span_once('% TODO(ARAV): C3/O3')
b, _ = span_once(r'\bibliographystyle{IEEEtran}')
deleted = t[a:b]
for must in (r'\subsection{Author Contributions}', r'\subsection{Competing Interests}', r'\subsection{AI Use}'):
    assert must in deleted, must
assert r'\subsection{Funding' not in deleted
t = t[:a] + t[b:]
log.append({'change': 'C13', 'search': '% TODO(ARAV): C3/O3 ... up to \\bibliographystyle', 'action': 'deleted TODO, Author Contributions, Competing Interests, AI Use', 'found': 1})

# ---------------------------------------------------------------- C14
C14 = open(os.path.join(W, '_tools', 'pass2_c14.tex'), encoding='utf-8').read().strip('\n')
a, b = span_once(r'\label{sec:discussion}')
c, _ = span_once(r'\subsection{Limitations}')
old_disc = t[b:c]
t = t[:b] + '\n\n' + C14 + '\n\n' + t[c:]
log.append({'change': 'C14', 'search': r'\label{sec:discussion} ... \subsection{Limitations}', 'action': 'replaced Discussion body',
            'old_words': len(old_disc.split()), 'new_words': len(C14.split())})

# ---------------------------------------------------------------- C15
insert_after('C15', 'supplying three adjacent slices tested only a small part of that.',
             ' Two of the four metadata variables, eTIV and nWBV, were measured by OASIS-1 from the original three-dimensional scans, so the metadata floor carries volumetric information that the slices lack.')
replace('C15', "Hyperparameters were carried over rather than re-tuned in a nested loop, including for ResNet-50, so the architecture check tests whether the protocol's conclusions change, not which architecture is better.",
        r"Hyperparameters were set once, under an earlier session-grouped protocol on the same participants, and carried over unchanged to every objective, cohort, partition and both architectures. This keeps the comparison even, but no setting was optimized for the corrected protocol, so the architecture check tests whether the protocol's conclusions change, not which architecture is better. Checkpoints were chosen by validation accuracy, on 27 participants per fold of the restricted cohort with 3 or 4 at CDR~$\geq$~1, which favors the majority class and may understate detection of the rarest class. Re-tuning and volumetric input could both raise what the networks reach. Neither bears on the composition and unit-of-scoring results, which concern the cohort and the scoring rather than the models.")

# ---------------------------------------------------------------- C16
replace('C16', 'Normalisation &', 'Normalization &')
replace('C16', r'\textit{Optimisation}', r'\textit{Optimization}')
replace('C16', 'Initialisation seed &', 'Initialization seed &')

# ---------------------------------------------------------------- C18
replace('C18', r'Second backbone & \multicolumn{2}{l}{ResNet-50, ImageNet-1k pretrained, same head and schedule (architecture check only)} \\',
        r'Second backbone & \multicolumn{2}{l}{ResNet-50, ImageNet-1k pretrained, same head and schedule, 24.56 million parameters (architecture check only)} \\')
replace('C18', 'A ResNet-50 run on the restricted cohort took a median of 17 to 20 minutes per objective.',
        'A ResNet-50 run on the restricted cohort (about 24.56 million parameters) took a median of 17 to 20 minutes per objective.')

# ---------------------------------------------------------------- 6.1 bibliography
if '@article{song2026hfca' in bib:
    raise SystemExit('STOP: song2026hfca already in sample.bib')
m = re.search(r'@\w+\{phipson2010permutation,.*?\n\}', bib, re.S)
entry = m.group(0)
pages = re.search(r'pages\s*=\s*\{([^}]*)\}', entry)
log.append({'change': '6.1', 'check': 'phipson2010permutation pages', 'value': pages.group(1) if pages else None})
assert pages and pages.group(1).strip() == '39', 'phipson pages not 39'
n_o8 = len(re.findall(r'^[^\n]*TODO\(ARAV\): O8[^\n]*\n', bib, re.M))
bib = re.sub(r'^[^\n]*TODO\(ARAV\): O8[^\n]*\n', '', bib, flags=re.M)
log.append({'change': '6.1', 'action': 'removed O8 TODO lines', 'found': n_o8})
bib = bib.rstrip('\n') + '''

@article{song2026hfca,
  author  = {Song, H. and Xie, J. and Liang, L. and Wang, Y.},
  title   = {Enhancing object detection in remote sensing imagery through hybrid feature consistency alignment},
  journal = {Journal of Big Data},
  volume  = {13},
  number  = {1},
  pages   = {142},
  year    = {2026},
  doi     = {10.1186/s40537-026-01490-w}
}
'''
log.append({'change': '6.1', 'action': 'added song2026hfca'})

if '--dry' in sys.argv:
    print('dry run ok,', len(log), 'log entries')
else:
    open(SRC, 'w', encoding='utf-8', newline='\n').write(t)
    open(BIB, 'w', encoding='utf-8', newline='\n').write(bib)
    json.dump(log, open(os.path.join(W, '_audit', 'pass2_apply_log.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('applied', len(log), 'log entries')
