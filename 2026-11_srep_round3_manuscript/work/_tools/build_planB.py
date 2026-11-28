"""Build Plan B (spec Section 4.5) from the Plan A main.tex, without touching it.
Outputs work/planB/main.tex and work/planB/supplementary.tex, plus work/overleaf_upload_planB/.
Main text keeps 8 display items; the rest move to a Supplementary Information document with literal S-numbers."""
import os, re, shutil, hashlib
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()

MAIN_KEEP = ['tab:eval_designs', 'tab:cohort', 'fig:floors', 'tab:main_results', 'fig:null_perclass',
             'tab:calibration', 'fig:partition_seed_spread', 'tab:architecture']
SUPP_TAB = ['tab:subject_distribution', 'tab:loss_objectives', 'tab:training_config', 'tab:variability_sources',
            'tab:regenerated', 'tab:perfold']
SUPP_FIG = ['fig:augmentation_panel_demented', 'fig:age_confound', 'fig:curves', 'fig:reliability',
            'fig:gamma_ladder', 'fig:confusion_pooled', 'fig:variance']

def float_span(src, label):
    i = src.index('\\label{%s}' % label)
    b = max(src.rfind('\\begin{table', 0, i), src.rfind('\\begin{figure', 0, i))
    env = re.match(r'\\begin\{([a-z]+\*?)\}', src[b:]).group(1)
    e = src.index('\\end{%s}' % env, i) + len('\\end{%s}' % env)
    if src[e:e+1] == '\n':
        e += 1
    return b, e

# ---------- 1. pull the moved floats out of the main text ----------
B = A
moved = {}
for lab in SUPP_TAB + SUPP_FIG:
    if lab in ('fig:age_confound', 'fig:variance'):   # not in the Plan A main text; added below from the spec
        continue
    b, e = float_span(B, lab)
    moved[lab] = B[b:e]
    B = B[:b] + B[e:]

# Plan B additions to the moved / new floats (spec FIG-3, FIG-10, table 4.1 footnote)
moved['fig:age_confound'] = r"""\begin{figure}[ht]
    \centering
    \includegraphics[width=\linewidth]{figures/new_round3/fig_age_confound_composition.png}
    \caption{Image level, the five objectives run in both cohorts (registered analysis). (a) Accuracy of models trained and tested on the full cohort (grey), trained on the full cohort and tested on the restricted cohort (squares), and trained and tested on the restricted cohort (blue). Dashed lines: image-level accuracy of always predicting CDR~0 in each cohort ($77.77\%$ full, $51.83\%$ restricted). (b) Accuracy on the restricted cohort of the restricted-trained model minus the full-trained model, with $95\%$ participant-clustered bootstrap intervals (2{,}000 resamples), reported descriptively. Changing the test cohort moved accuracy by 25.2 to 26.6 points; changing the training cohort moved it by $-0.95$ to $+2.37$ points, with every interval containing zero.}
    \label{fig:age_confound}
\end{figure}
"""
moved['fig:variance'] = r"""\begin{figure}[ht]
    \centering
    \includegraphics[width=0.95\linewidth]{figures/unchanged_30sep/fig_variance_decomposition.png}
    \caption{Full cohort, image-level accuracy. Left: the seven objectives on each of the five participant-grouped test folds at one initialization seed (horizontal lines, means). Right: FA-FL and weighted cross-entropy retrained on fold 0 with seeds 42, 88, 101, 256 and 2024. Fold-to-fold spread combines different training data and different test participants. All values were recomputed from the saved per-run confusion matrices. The participant-level comparison of regenerated partitions and seeds on the restricted cohort is in main-text Figure~3.}
    \label{fig:variance}
\end{figure}
"""
fn_old = "are given in the text. The identical WCE"
assert moved['tab:variability_sources'].count(fn_old) == 1
moved['tab:variability_sources'] = moved['tab:variability_sources'].replace(
    fn_old, "are given in the main text and in Supplementary Fig.~\\ref{fig:variance}. The identical WCE")

# ---------- 2. main text: literal supplementary references ----------
snum = {l: 'S%d' % (i + 1) for i, l in enumerate(SUPP_TAB)}
snum.update({l: 'S%d' % (i + 1) for i, l in enumerate(SUPP_FIG)})
def sref_main(text):
    # plural forms first
    text = text.replace('Tables~\\ref{tab:variability_sources} and~\\ref{tab:regenerated}',
                        'Supplementary Tables~S4 and~S5')
    for lab, n in snum.items():
        kind = 'Table' if lab.startswith('tab:') else 'Fig.'
        text = re.sub(r'(?:Table|Figure)~?\s*\\ref\{%s\}' % re.escape(lab), 'Supplementary %s~%s' % (kind, n), text)
    return text
B = sref_main(B)

# Plan B text additions in the main text (spec R2, R7)
r2 = "cost $25.2$ to $26.6$ points. The young, unassessed"
assert B.count(r2) == 1
B = B.replace(r2, "cost $25.2$ to $26.6$ points (Supplementary Fig.~S2). The young, unassessed")
r7 = "(weighted cross-entropy) points across five seeds on fold 0;"
assert B.count(r7) == 1
B = B.replace(r7, "(weighted cross-entropy) points across five seeds on fold 0 (Supplementary Fig.~S7);")
B = B.replace('% DISPLAY ITEMS: Plan A (19 display items in the main text) is the submission version; Plan B is a draft in planB/',
              '% DISPLAY ITEMS: Plan B draft (8 main-text items; Supplementary Information in supplementary.tex). Plan A is the submission version.')
# a short pointer to the Supplementary Information in the back matter, before Funding
fund = '\\subsection{Funding Declaration Statement}'
assert B.count(fund) == 1
B = B.replace(fund, '\\subsection{Supplementary Information}\n\nSupplementary Tables S1 to S6 and Supplementary Figures S1 to S7 are provided in a separate Supplementary Information file.\n\n' + fund)

# ---------- 3. checks on the main text ----------
left = [l for l in SUPP_TAB + SUPP_FIG if '\\ref{%s}' % l in B or '\\label{%s}' % l in B]
assert not left, left
labels_B = re.findall(r'\\label\{((?:fig|tab):[^}]*)\}', B)
assert sorted(labels_B) == sorted(MAIN_KEEP), labels_B
main_tab = [l for l in labels_B if l.startswith('tab:')]
main_fig = [l for l in labels_B if l.startswith('fig:')]
mnum = {l: str(i + 1) for i, l in enumerate(main_tab)}
mnum.update({l: str(i + 1) for i, l in enumerate(main_fig)})

# ---------- 4. supplementary document ----------
def sref_supp(text):
    # references from a supplementary item to a main-text item become literal main-text numbers
    for lab, n in mnum.items():
        kind = 'Table' if lab.startswith('tab:') else 'Figure'
        text = re.sub(r'(?:Table|Figure)~?\s*\\ref\{%s\}([a-z](?:,\s?[a-z])*)?' % re.escape(lab),
                      lambda m: 'main-text %s~%s%s' % (kind, n, m.group(1) or ''), text)
    return text
pre = A.split('\\title{')[0]
title = re.search(r'\\title\{(.*?)\}\n', A).group(1)
authblock = A[A.index('\\author[1]'):A.index('\\keywords')]
body = []
# pass 2 (prompt Section 7.4): one "Supports" line after each moved item
SUPPORTS = {
    'tab:subject_distribution': "Methodology, ``Partitioning and Reproducibility'': every participant is tested exactly once, and the two sessions of each two-session participant stay in one partition.",
    'tab:loss_objectives': "Model Architecture, ``Proposed Method: FA-FL'' and the comparison objectives: the configuration of each objective.",
    'tab:training_config': "Model Architecture, ``Training Protocol and Evaluation'': the training settings held constant across objectives, partitions and seeds.",
    'tab:variability_sources': "Results, ``Robustness'': partition variation and seed variation measured separately (Reviewer 2's request).",
    'tab:regenerated': "Results, ``Robustness'': the accuracy verdict in 39 of 45 objective-partition pairs and each objective's spread across regenerated partitions.",
    'tab:perfold': "Results, ``Robustness'': the per-fold participant-level spread on the published partition.",
    'fig:augmentation_panel_demented': "Methodology, ``Dataset and Preprocessing'': the augmentation does not visibly distort anatomy.",
    'fig:age_confound': "Results, ``Where the Accuracy Comes From'': the accuracy drop comes from who is tested, not from what the models were trained on (Reviewer 1, third point).",
    'fig:curves': "Results, ``Threshold-Free Discrimination'': the objectives cannot be told apart on ranking either.",
    'fig:reliability': "Results, ``Calibration'': FA-FL's raw image-level calibration, before the advantage is lost at the participant level.",
    'fig:gamma_ladder': "Results, ``FA-FL against its own controls'': FA-FL calibrates like focal loss at a similar fixed exponent.",
    'fig:confusion_pooled': "Results, ``Error Structure'': errors run to the adjacent class, and LDAM assigns none of the 23 CDR~$\\geq$~1 participants to that class.",
    'fig:variance': "Results, ``Robustness'': the earlier full-cohort fold and seed comparison, kept for continuity with the previous version.",
}
assert set(SUPPORTS) == set(SUPP_TAB + SUPP_FIG)
for lab in SUPP_TAB + SUPP_FIG:
    body.append(sref_supp(moved[lab]).rstrip('\n') + '\n\n\\noindent\\textit{Supports:} ' + SUPPORTS[lab] + '\n')
items = '\n\\clearpage\n'.join(x.strip() + '\n' for x in body)
items = items.replace('\\begin{figure}[H]', '\\begin{figure}[ht]')
supp = (pre + '\\title{Supplementary Information: ' + title + '}\n' + authblock +
        '\\keywords{Alzheimer\'s disease, Benchmark evaluation, Calibration, Class imbalance, Deep learning, Medical image classification, Reproducibility.}\n\n'
        '\\begin{abstract}\nThis file contains Supplementary Tables S1 to S6 and Supplementary Figures S1 to S7 for the article "' + title +
        '". Items are numbered in the order in which they are first cited in the main text. References to main-text tables and figures use their main-text numbers.\n\\end{abstract}\n\n'
        '\\begin{document}\n\n\\flushbottom\n\\maketitle\n\\renewcommand{\\thetable}{S\\arabic{table}}\n\\renewcommand{\\thefigure}{S\\arabic{figure}}\n\\renewcommand{\\tablename}{Supplementary Table}\n\\renewcommand{\\figurename}{Supplementary Figure}\n\n'
        + items + '\n\\end{document}\n')
supp = supp.replace('``', '``')
# remaining refs in supp must point to supp labels
supp_labels = set(re.findall(r'\\label\{([^}]*)\}', supp))
bad = [r for r in re.findall(r'\\ref\{([^}]*)\}', supp) if r not in supp_labels]
assert not bad, bad
assert '\\cite' not in items, 'supplementary items contain citations: add a bibliography'

# ---------- 5. write ----------
out = os.path.join(W, 'planB'); os.makedirs(out, exist_ok=True)
open(os.path.join(out, 'main.tex'), 'w', encoding='utf-8', newline='\n').write(B)
open(os.path.join(out, 'supplementary.tex'), 'w', encoding='utf-8', newline='\n').write(supp)
up = os.path.join(W, 'overleaf_upload_planB')
if os.path.exists(up): shutil.rmtree(up)
os.makedirs(up)
for f in ('main.tex', 'supplementary.tex'):
    shutil.copy2(os.path.join(out, f), os.path.join(up, f))
for f in ('sample.bib', 'wlscirep.cls'):
    shutil.copy2(os.path.join(W, f), os.path.join(up, f))
shutil.copytree(os.path.join(W, 'figures'), os.path.join(up, 'figures'))
print('main-text tables:', [(l, mnum[l]) for l in main_tab])
print('main-text figures:', [(l, mnum[l]) for l in main_fig])
print('supplementary:', snum)
for f in ('main.tex', 'supplementary.tex'):
    print(hashlib.md5(open(os.path.join(out, f), 'rb').read()).hexdigest(), 'planB/' + f)
