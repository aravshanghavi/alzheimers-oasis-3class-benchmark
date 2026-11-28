"""Pass-2 checks (prompt Section 10) for one main.tex (Plan A or Plan B), plus evidence re-reads.
Usage: python -I _tools/verify_pass2.py <main.tex> [supplementary.tex]
"""
import csv, glob, json, os, re, sys
from collections import Counter

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(W))
MAIN = sys.argv[1]
SUPP = sys.argv[2] if len(sys.argv) > 2 else None
src = open(MAIN, encoding='utf-8').read()
bibp = os.path.join(os.path.dirname(MAIN), 'sample.bib')
bib = open(bibp if os.path.exists(bibp) else os.path.join(W, 'sample.bib'), encoding='utf-8').read()
out = []


def rep(name, ok, detail=''):
    out.append('[%s] %s%s' % ('PASS' if ok else 'FAIL' if ok is False else 'INFO', name, (': ' + str(detail)) if detail != '' else ''))


def nocomment(t):
    return '\n'.join(re.sub(r'(?<!\\)%.*$', '', l) for l in t.split('\n'))


body = nocomment(src)
doc = body.split('\\begin{document}', 1)[1]
flat = re.sub(r'\s+', ' ', body)


def has(s, n=None):
    c = flat.count(re.sub(r'\s+', ' ', s))
    return c if n is None else c == n


# ---------------- 2. numbers, with evidence re-read
t30 = list(csv.DictReader(open(os.path.join(ROOT, '2026-09_instrumented_arms/analysis/outputs/t30_ece_estimator_robustness.csv'))))
p184 = [x for x in t30 if x['family'] == 'gamma_control_ece' and x['reference'] == 'Focal g=2.00' and x['estimator'] == 'pooled'
        and x['binning'] == 'equal width' and x['n_bins_requested'].startswith('15') and x['bootstrap'].startswith('fold clustered')]
rep('2 C4 evidence: gamma_control_ece FA-FL vs focal 2.0 (pooled, 15 equal-width bins, fold-clustered, 10,000)',
    len(p184) == 1 and abs(float(p184[0]['p_bootstrap']) - 0.0184) < 1e-9 and p184[0]['alpha_used'].startswith('0.0166'),
    'p=%s alpha=%s n=%s' % (p184[0]['p_bootstrap'], p184[0]['alpha_used'], p184[0]['n_bootstrap']) if p184 else 'row missing')
rep('2 C4 text: "$p = 0.018$ against a threshold of $0.0167$"', has('($p = 0.018$ against a threshold of $0.0167$)', 1))
fam = Counter()
for x in t30:
    if x['family'] != 'undeclared':
        fam[(x['family'], x['alpha_used'])] += 0
reg = open(os.path.join(ROOT, '2026-09_instrumented_arms/analysis/_registry.py'), encoding='utf-8').read()
sizes = {k: int(re.search(r'Family\("%s",.*?n_declared=(\d+)' % k, reg, re.S).group(1)) for k in
         ['objective_ece', 'objective_ece_participant', 'gamma_control_ece', 'age60_objective_ece', 'age60_gamma_control_ece']}
rep('2 C3 family sizes in _registry.py (expect 6, 6, 3, 3, 4)', list(sizes.values()) == [6, 6, 3, 3, 4], sizes)
rep('2 C3 alpha_used in t30', sorted({a for _, a in fam}) == ['0.008333', '0.012500', '0.016667'], sorted({a for _, a in fam}))
rep('2 C3 text: thresholds 0.0083, 0.0167 (x2), 0.0125 stated', has('($0.05/6 = 0.0083$', 1) and has('($0.05/3 = 0.0167$)', 1) and has('restricted cohort ($0.0167$)', 1) and has('($0.05/4 = 0.0125$)', 1))

t40 = list(csv.DictReader(open(os.path.join(ROOT, '2026-09_instrumented_arms/analysis/outputs/t40_cdr05_collapse.csv'))))
m40 = [x for x in t40 if x['kind'] == 'vs_constant' and x['cohort'] == 'restricted' and x['reduction'] == 'CDR 0.5 merged into CDR >= 1' and x['metric'] == 'accuracy percent']
ps = sorted(float(x['p_bootstrap']) for x in m40)
ds = sorted(float(x['difference']) for x in m40)
rep('2 C8 evidence: 8 restricted arms, differences 10.8 to 14.5, p 0.0064 to 0.0484, all above 0.05/8 = 0.00625',
    len(m40) == 8 and round(ds[0], 1) == 10.8 and round(ds[-1], 1) == 14.5 and ps[0] == 0.0064 and ps[-1] == 0.0484 and ps[0] > 0.05 / 8,
    'n=%d d=[%.2f, %.2f] p=[%.4f, %.4f]' % (len(m40), ds[0], ds[-1], ps[0], ps[-1]))
rep('2 C8 text: "all eight imbalance-aware arms"', has('raised all eight imbalance-aware arms above the constant predictor', 1))

fp = sorted(glob.glob(os.path.join(ROOT, '2026-08_srep_revision_participant_level/experiments/exp05_leakage_ablation/outputs/*FA_FL__fold*/fold_participants.csv')))
o61 = []
for f in fp:
    rows = {r['session_id']: r['split'] for r in csv.DictReader(open(f)) if r['participant_id'] == 'OAS1_0061'}
    o61.append(rows)
tested = [r for r in o61 if 'test' in r.values()]
rep('2 C9 evidence: OAS1_0061 other session never in train when tested', len(tested) == 2 and all(sorted(r.values()) == ['test', 'val'] for r in tested), tested)
did = open(os.path.join(ROOT, '2026-08_srep_revision_participant_level/analysis/outputs/leakage_powered_note.txt'), encoding='utf-8').read()
rep('2 C9 evidence: 18 treated, 329 controls', 'treated  (n=18)' in did and 'control  (n=329)' in did)
rep('2 C9 text: "18 of the 19 two-session participants"', has('18 of the 19 two-session participants', 1))

vs = {}
for f in glob.glob(os.path.join(ROOT, '2026-09_instrumented_arms/experiments/exp10_age60_main/outputs/*/fold_participants.csv')):
    fold = re.search(r'__(fold\d)__', f).group(1)
    v = {r['participant_id']: r['class_3'] for r in csv.DictReader(open(f)) if r['split'] == 'val'}
    vs.setdefault(fold, set()).add((len(v), sum(1 for c in v.values() if c.startswith('2'))))
rep('2 C15 evidence: 27 validation participants per fold, 3 or 4 at CDR>=1', all(s == {(27, 4)} or s == {(27, 3)} for s in vs.values()), dict(sorted(vs.items())))
rep('2 C15 text', has('on 27 participants per fold of the restricted cohort with 3 or 4 at CDR~$\\geq$~1', 1))

r10 = open(os.path.join(ROOT, '2026-10_srep_round3_split_seed_variability/analysis/outputs/R10_SUMMARY_age60_cdr.md'), encoding='utf-8').read()
rep('2 C7 evidence: Kendall W accuracy 0.268; 1/m with m = 5 is 0.20', "Kendall's W, accuracy (%): 0.268" in r10)
rep('2 C7 text', has("(Kendall's $W = 0.27$, against about $0.20$ expected if the rankings were random)", 1))

acc = {x['arm']: float(x['value']) for x in t40 if x['kind'] == 'value' and x['cohort'] == 'full' and x['reduction'] == 'three class, no reduction' and x['metric'] == 'accuracy percent'}
seven = sorted(v for k, v in acc.items() if k != 'Constant majority')
rep('2 C14 evidence: seven full-cohort objectives 77.81 to 79.25, constant 76.66', len(seven) == 7 and round(seven[0], 2) == 77.81 and round(seven[-1], 2) == 79.25 and round(acc['Constant majority'], 2) == 76.66,
    (round(seven[0], 2), round(seven[-1], 2), round(acc['Constant majority'], 2)))
rep('2 C14 evidence: tab:main_results range 0.7781 to 0.7925, constant 0.7666', has('& 0.7781 &', 2) and has('\\bfseries 0.7925', 1) and has('Constant (always CDR 0) & 0.7666', 1))
rep('2 C14 text: 77.8 to 79.3, 76.7 (x2), 77.8 of images', has('$77.8\\%$ to $79.3\\%$ of participants', 1) and has('reached $76.7\\%$', 1) and has('$76.7\\%$ of participants and $77.8\\%$ of images', 1))
rep('2 C14 cross-check: 76.66 and 77.77 stated elsewhere', has('$76.66\\%$') >= 2 and has('$77.77\\%$') >= 1)
rep('2 C14 text: 96 and 66 to 90 match the Introduction/Related Work', has('about $96\\%$') >= 2 and has('$66\\%$ to $90\\%$') >= 2)
rep('2 C14 cross-check: null maximum 49.40 below 51.20 (E14)', has('$30.72\\%$ to $49.40\\%$, against $51.20\\%$', 1))

rn = [json.load(open(f))['model_parameters'] for f in glob.glob(os.path.join(ROOT, '2026-10_srep_round3_split_seed_variability/experiments/exp24_age60_arch_resnet50/outputs/*/metrics.json'))]
eb = [json.load(open(f))['model_parameters'] for f in glob.glob(os.path.join(ROOT, '2026-09_instrumented_arms/experiments/exp10_age60_main/outputs/*/metrics.json'))]
rep('2 C18 evidence: 45 ResNet-50 runs at 24,558,659; EfficientNet-B0 4,664,959', len(rn) == 45 and all(r['total'] == 24558659 for r in rn) and all(r['total'] == 4664959 for r in eb), (len(rn), len(eb)))
suppflat = re.sub(r'\s+', ' ', open(SUPP, encoding='utf-8').read()) if SUPP else ''
n2456 = has('24.56 million parameters') + suppflat.count('24.56 million parameters')
n466 = has('4.66 million') + suppflat.count('4.66 million')
rep('2 C18 text: 24.56 million (x2 across main%s), 4.66 million kept' % (' + supplement' if SUPP else ''), n2456 == 2 and n466 >= 1, (n2456, n466))
rep('2 C4 text: 1.90 labelled full cohort, averaged over folds', has('on the full cohort was approximately $1.90$ (averaged over folds)', 1))

# ---------------- 3. forbidden strings (raw source, comments included)
forb = ['0.0175', 'spreadsheet', 'analysis changelog recorded', 'prediction recorded', '[ARAV TO FILL', '[ARAV TO CONFIRM]',
        'AI-use statement', 'Competing Interests', 'Author Contributions', 'TODO(ARAV): O12', 'TODO(ARAV): C3', 'Normalisation', 'Optimisation', 'Initialisation']
for f in forb:
    n = src.count(f)
    rep('3 forbidden "%s" absent' % f, n == 0, n if n else '')
pro = re.sub(r'\$[^$]*\$', '', doc)
pro = re.sub(r'\\begin\{tabular\}.*?\\end\{tabular\}', '', pro, flags=re.S)
dashes = [pro[max(0, m.start() - 40):m.end() + 40].replace('\n', ' ') for m in re.finditer(r'\u2014|\u2013|---|(?<![-!])--(?!-)', pro)]
rep('3 no em/en dash, --- or -- in prose', not dashes, dashes)
for w in [r'\bbest\b', r'\bfirst\b', r'state of the art', r'\bproven\b', r'\bnovel\b']:
    rep('3 word %s (review each; claims about this work are forbidden)' % w, None, ' || '.join(doc[max(0, m.start() - 50):m.end() + 40].replace('\n', ' ') for m in re.finditer(w, doc)) or 'none')

# ---------------- 4. markers that must remain
rep('4 [NEW ZENODO DOI] present', '[NEW ZENODO DOI]' in src)
rep('4 Zenodo TODO comment present', '% TODO(ARAV): O2/OI-2, insert the DOI of the new Zenodo version.' in src)
rep('4 ethics TODO and sentence present', '% TODO(ARAV): confirm the consent and approval wording against Marcus et al. (2007)' in src and has('This study is a secondary analysis of de-identified data', 1))
rep('4 Data Availability and Code Availability headings', has('\\subsection{Data Availability}', 1) and has('\\subsection{Code Availability}', 1) and src.index('\\subsection{Code Availability}') < src.index('% TODO(ARAV): O2/OI-2'))

# ---------------- 5. labels and refs
labels = re.findall(r'\\label\{([^}]*)\}', body)
refs = [x.strip() for m in re.finditer(r'\\(?:ref|eqref|autoref|cref|pageref)\{([^}]*)\}', body) for x in m.group(1).split(',')]
dup = [k for k, v in Counter(labels).items() if v > 1]
rep('5 no duplicate labels', not dup, dup)
rep('5 every \\ref resolves', not sorted(set(refs) - set(labels)), sorted(set(refs) - set(labels)))
unc = [l for l in labels if re.match(r'(fig|tab):', l) and l not in refs]
rep('5 every figure/table cited', not unc, unc)
rep('5 sec:discussion_prior exists', 'sec:discussion_prior' in labels)

# ---------------- 6. citations
keys = set(re.findall(r'@\w+\{([^,\s]+),', bib))
cited = [k.strip() for c in re.findall(r'\\cite\{([^}]*)\}', body) for k in c.split(',')]
rep('6 every \\cite key in sample.bib', not sorted(set(cited) - keys), sorted(set(cited) - keys))
rep('6 song2026hfca cited once', cited.count('song2026hfca') == 1, cited.count('song2026hfca'))
rep('6 no uncited bib entries', not sorted(keys - set(cited)), sorted(keys - set(cited)))
rep('6 phipson2010permutation pages 39, no O8 TODO', re.search(r'phipson2010permutation,.*?pages\s*=\s*\{39\}', bib, re.S) is not None and 'TODO(ARAV): O8' not in bib)

# ---------------- 7. counts
ab = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', body, re.S).group(1)
abw = len(re.sub(r'\\[a-zA-Z]+|[{}$~]', ' ', ab).split())
rep('7 abstract words (limit 200)', abw <= 200, abw)
caps = []
for m in re.finditer(r'\\caption\{', body):
    i, d = m.end(), 1
    while d:
        d += {'{': 1, '}': -1}.get(body[i], 0)
        i += 1
    caps.append(len(re.sub(r'\\[a-zA-Z]+|[{}$~]', ' ', body[m.end():i - 1]).split()))
rep('7 longest caption words (limit 350)', max(caps) <= 350, max(caps))
nf = len(re.findall(r'\\begin\{figure\*?\}', doc))
nt = len(re.findall(r'\\begin\{table\*?\}', doc))
rep('8 display items in main text', None, '%d figures + %d tables = %d' % (nf, nt, nf + nt))

# ---------------- 9. source checks (no compiler)
def bal(t):
    t2 = re.sub(r'\\[{}%]', '', nocomment(t))
    return t2.count('{') - t2.count('}')


for name, t in [('main', src)] + ([('supplementary', open(SUPP, encoding='utf-8').read())] if SUPP else []):
    rep('9 %s brace balance' % name, bal(t) == 0, bal(t))
    tc = nocomment(t)
    rep('9 %s \\begin/\\end paired' % name, Counter(re.findall(r'\\begin\{([^}]*)\}', tc)) == Counter(re.findall(r'\\end\{([^}]*)\}', tc)))
print('\n'.join(out))
print('SUMMARY: %d PASS, %d FAIL, %d INFO' % tuple(sum(1 for o in out if o.startswith('[' + k)) for k in ('PASS', 'FAIL', 'INFO')))
