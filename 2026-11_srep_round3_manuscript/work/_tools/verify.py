"""Section 14 verification checks for the Round 3 manuscript. Read-only on inputs; prints a report.
Usage: python -I _tools/verify.py [main.tex]
"""
import hashlib, re, sys, os, csv
from collections import Counter

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.join(W, sys.argv[1] if len(sys.argv) > 1 else 'main.tex')
ROOT = os.path.dirname(os.path.dirname(W))
INPUT = os.path.join(os.path.dirname(W), 'inputs', '30sep_submission', 'main.tex')
MANIFEST = os.path.join(ROOT, '2026-11_srep_round3_figures', 'FIGURE_MANIFEST.csv')

def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()

src = open(MAIN, encoding='utf-8').read()
bib = open(os.path.join(W, 'sample.bib'), encoding='utf-8').read()
out = []
def rep(name, ok, detail=''):
    out.append(f"[{'PASS' if ok else 'FAIL' if ok is False else 'INFO'}] {name}" + (f": {detail}" if detail else ''))

# 1 base integrity
rep('1 input main.tex MD5', md5(INPUT) == '995e120aca9b3a0edf8e630f6c29dcee', md5(INPUT))

# strip comments for prose checks
def nocomment(t):
    return '\n'.join(re.sub(r'(?<!\\)%.*$', '', l) for l in t.split('\n'))
body = nocomment(src)
doc = body.split('\\begin{document}', 1)[1] if '\\begin{document}' in body else body
abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', body, re.S).group(1)

# 3 stale values
def hits(pat, text=body):
    return [text[max(0, m.start()-60):m.end()+60].replace('\n', ' ') for m in re.finditer(pat, text)]
h46 = hits(r'4\.6\$? to \$?5\.8')
rep('3 "4.6 to 5.8" only in R3 history sentence', len(h46) == 1 and 'first five replicates' in h46[0], str(h46))
rep('3 "1/6" absent', not hits(r'1/6'), str(hits(r'1/6')))
rep('3 "five permuted-label replicates" only as history (D4)', all('had overstated' in h for h in hits(r'five permuted-label replicates')), str(hits(r'five permuted-label replicates')))
rep('3 "about five times" absent', not hits(r'about five times'))
rep('3 "3.11" absent', not hits(r'3\.11'))

# 4 forbidden content
cl = hits(r'clearest')
rep('4 "clearest" only as D2 history phrase', all('clearest class with five replicates' in h for h in cl), str(cl))
rep('4 "fixed random seed for data partitioning" absent', not hits(r'fixed random seed for data partitioning'))
rep('4 "Computational Efficiency" absent', not hits(r'Computational Efficiency'))
for w in [r'\bbest\b', r'\bfirst\b', r'\bnovel\b', r'state of the art', r'\bSOTA\b', r'\bproven\b', r'\bmust\b']:
    rep(f'4 word {w} (review each)', None, ' || '.join(hits(w, doc)) or 'none')
rob = src[src.index('\\label{sec:robustness}'):src.index('\\subsection{Session-Level Leakage')]
rep('4 Alahmari absent from Robustness', 'alahmari' not in rob)
for k in ['wang2025gnnfiredoor', 'wang2025transformerfiredoor', 'Causal', 'Cao']:  # pass 2, D8: HFCA (remote sensing) is now cited on purpose
    rep(f'4 no citation/mention of {k}', k.lower() not in (src + bib).lower() or k == 'Cao' and not re.search(r'\bCao,? Fu', src + bib), '')

# 5 seed qualifier
for pat in [r'five seeds', r'five initialization seeds', r'seeds on every fold', r'with five seeds']:
    rep(f'5 "{pat}" contexts (check each names WCE/FA-FL or two objectives)', None, ' || '.join(hits(pat, doc)) or 'none')

# 6 known-answer wording
rep('6 no "below the permuted-label floor"', not hits(r'below (the )?permuted-label (floor|null)'))

# 7 scope words
rep("7 \"Alzheimer's disease classification\" hits (check scope)", None, ' || '.join(hits(r"Alzheimer's disease classification", doc)))

# 8 labels and refs
labels = re.findall(r'\\label\{([^}]*)\}', body)
refs = [x.strip() for m in re.finditer(r'\\(?:ref|eqref|autoref|cref|pageref)\{([^}]*)\}', body) for x in m.group(1).split(',')]
dup = [k for k, v in Counter(labels).items() if v > 1]
rep('8 no duplicate labels', not dup, str(dup))
und = sorted(set(refs) - set(labels))
rep('8 every \\ref resolves', not und, str(und))
uncited = [l for l in labels if re.match(r'(fig|tab):', l) and l not in refs]
rep('8 every figure/table label cited in text', not uncited, str(uncited))
# order of floats
order = re.findall(r'\\label\{((?:fig|tab):[^}]*)\}', body)
figs = [l for l in order if l.startswith('fig:')]
tabs = [l for l in order if l.startswith('tab:')]
rep('8 figure numbering (source order)', None, ', '.join(f'Fig {i+1} {l}' for i, l in enumerate(figs)))
rep('8 table numbering (source order)', None, ', '.join(f'Table {i+1} {l}' for i, l in enumerate(tabs)))
firstref = []
for l in figs + tabs:
    m = re.search(r'\\ref\{' + re.escape(l) + r'\}', body)
    firstref.append((m.start() if m else -1, l))
rep('8 first-citation order (figures)', None, ', '.join(l for _, l in sorted(x for x in firstref if x[1].startswith('fig:'))))
rep('8 first-citation order (tables)', None, ', '.join(l for _, l in sorted(x for x in firstref if x[1].startswith('tab:'))))

# 9 figures
allowed = {'figures/unchanged_30sep/fig_augmentation_CDR_ge1.png', 'figures/unchanged_30sep/fig_floors.png',
           'figures/new_round3/fig_age_confound_composition.png', 'figures/new_round3/fig_null_perclass_19rep.png',
           'figures/unchanged_30sep/fig_roc_full.png', 'figures/unchanged_30sep/fig_ap_ci_full.png',
           'figures/unchanged_30sep/fig_reliability_full.png', 'figures/unchanged_30sep/fig_gamma_ladder.png',
           'figures/unchanged_30sep/fig_confusion_full.png', 'figures/new_round3/fig_partition_seed_spread.png',
           'figures/unchanged_30sep/fig_variance_decomposition.png'}
paths = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', body)
man = {r['file']: r['md5'] for r in csv.DictReader(open(MANIFEST, encoding='utf-8'))}
bad = [p for p in paths if p not in allowed]
rep('9 every \\includegraphics path in spec table 4.4.0b', not bad, str(bad))
missing = [p for p in paths if not os.path.exists(os.path.join(W, p))]
rep('9 every figure file exists in work', not missing, str(missing))
mism = [p for p in paths if man.get(p) and md5(os.path.join(W, p)) != man[p]]
rep('9 figure MD5s match manifest', not mism, f'{len(paths)} paths checked; mismatches {mism}')

# 10 citations
cites = [x.strip() for m in re.finditer(r'\\cite[a-z]*\{([^}]*)\}', body) for x in m.group(1).split(',') if x.strip()]
keys = set(re.findall(r'@\w+\s*\{\s*([^,\s]+)\s*,', bib))
rep('10 every \\cite key in sample.bib', not (set(cites) - keys), str(sorted(set(cites) - keys)))
new = ['he2016deep', 'nadeau2003inference', 'phipson2010permutation', 'kendall1939problem', 'wang2025faultclass',
       'wen2020convolutional', 'sifat2026subject', 'li2026repeated']
rep('10 every new bib entry cited', all(k in cites for k in new), str([k for k in new if k not in cites]))
rep('10 bib entries never cited (pre-existing)', None, str(sorted(keys - set(cites))))

# 11 counts
def words(t):
    t = re.sub(r'\$[^$]*\$', ' X ', t)
    t = re.sub(r'\\(?:cite|ref|label|url|href)\{[^}]*\}', ' ', t)
    t = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?', ' ', t)
    t = re.sub(r'[{}~]', ' ', t)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'.,%-]*", t))
rep('11 abstract words (<=200)', words(abstract) <= 200, str(words(abstract)))
caps = []
for m in re.finditer(r'\\caption\{', body):
    i = m.end(); d = 1; j = i
    while d:
        if body[j] == '{': d += 1
        elif body[j] == '}': d -= 1
        j += 1
    caps.append(words(body[i:j-1]))
rep('11 every caption <= 350 words', max(caps) <= 350, f'max {max(caps)} over {len(caps)} captions')
# main text outside Methods, references, legends: Introduction, Related Work, Results, Discussion, Conclusion
d2 = re.sub(r'\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}', ' ', doc, flags=re.S)
secs = re.split(r'(\\section\{[^}]*\})', d2)
tot = {}; cur = 'front'
for s in secs:
    m = re.match(r'\\section\{([^}]*)\}', s)
    if m: cur = m.group(1); continue
    tot[cur] = tot.get(cur, 0) + words(s.split('\\bibliographystyle')[0])
nonmethods = sum(v for k, v in tot.items() if k not in ('Methodology', 'Model Architecture', 'front'))
rep('11 words per section', None, str(tot))
rep('11 main-text words outside Methods/refs/legends (guideline 4,500; report only)', None, str(nonmethods))
nfig = len(re.findall(r'\\begin\{figure\*?\}', body)); ntab = len(re.findall(r'\\begin\{table\*?\}', body))
rep('11 display items in main text (limit 8; Plan A expected 19)', None, f'{nfig} figures + {ntab} tables = {nfig+ntab}')

# 12 style
prose = re.sub(r'\\begin\{(tabular|equation)\*?\}.*?\\end\{\1\*?\}', ' ', doc, flags=re.S)
prose = re.sub(r'\\cmidrule(\([^)]*\))?\{[^}]*\}', ' ', prose)
prose = re.sub(r'\$[^$]*\$', ' ', prose)
d = [prose[max(0, m.start()-40):m.end()+40] for m in re.finditer(r'\u2014|\u2013|---|--', prose)]
rep('12 no em/en dashes or -- in prose (outside tables/math)', not d, ' || '.join(d))
tabtext = ' '.join(re.findall(r'\\begin\{tabular\}.*?\\end\{tabular\}', doc, re.S))
dt = [tabtext[max(0, m.start()-30):m.end()+30] for m in re.finditer(r'\u2014|\u2013|(?<![\\a-z])--', tabtext)]
rep('12 no en/em dashes in tables', not dt, ' || '.join(dt))
rng = [prose[max(0, m.start()-30):m.end()+30] for m in re.finditer(r'(?<![\w.])\d+(\.\d+)?\s?\\?%?\s?-\s?\d', prose) if not re.search(r'(SHA|ResNet|OASIS|B0|F1)-?\d*$', prose[max(0, m.start()-8):m.start()+1])]
rep('12 no hyphenated numeric ranges in prose', not rng, ' || '.join(rng))
fp = [doc[max(0, m.start()-40):m.end()+40] for m in re.finditer(r"\b([Ww]e|[Oo]urs?|[Uu]s|[Oo]urselves)\b", re.sub(r'\$[^$]*\$', ' ', doc))]
rep('12 no authorial first person', not fp, ' || '.join(fp))
tw = [s[:80] for s in re.split(r'(?<=[.!?])\s+', doc) if re.match(r'(This|The present|In this) (work|paper|study)\b', s.strip())]
rep('12 sentences opening "This work/paper/study" (vary)', None, f'{len(tw)}: ' + ' || '.join(tw))
rep('12 no ellipsis', not re.search(r'\.\.\.|\u2026', prose))

# 14 structural (no compiler): braces and environments
def balance(t):
    t = re.sub(r'\\[{}%]', '', nocomment(t))
    return t.count('{') - t.count('}')
rep('14 brace balance (no compiler available)', balance(src) == 0, str(balance(src)))
envs = Counter(re.findall(r'\\begin\{([^}]*)\}', body)); ends = Counter(re.findall(r'\\end\{([^}]*)\}', body))
rep('14 \\begin/\\end balance', envs == ends, str((envs - ends) + (ends - envs)))
rep('placeholders and TODO markers', None, ' || '.join(re.findall(r'\[NEW ZENODO DOI\]|\[ARAV[^\]]*\]|\[AI-use[^\]]*\]', src)) + f' || TODO comments: {src.count("TODO(ARAV)")}')
print('\n'.join(out))
