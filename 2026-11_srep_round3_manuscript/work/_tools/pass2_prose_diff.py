"""Prompt Section 7.3: strip float environments from Plan A and Plan B main texts and diff the rest."""
import re, os, difflib
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def strip(p):
    t = open(os.path.join(W, p), encoding='utf-8').read()
    t = re.sub(r'\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}\n?', '', t, flags=re.S)
    # one sentence-ish unit per line so the diff is readable
    t = re.sub(r'\n{2,}', '\n\n', t)
    return re.split(r'(?<=[.;:])\s+|\n', t)


a, b = strip('main.tex'), strip(os.path.join('planB', 'main.tex'))
d = [x for x in difflib.unified_diff(a, b, 'planA', 'planB', n=0, lineterm='') if not x.startswith(('---', '+++', '@@'))]
minus = [x[1:] for x in d if x.startswith('-')]
plus = [x[1:] for x in d if x.startswith('+')]
print('changed units: %d removed, %d added' % (len(minus), len(plus)))
for x in d:
    print(x[:260])
# classify: every added unit must differ only by literal supplementary references / the SI pointer / the display comment
ok_pat = re.compile(r'Supplementary (Table|Tables|Fig\.|Figures)|Supplementary Information|DISPLAY ITEMS')
unexplained = [x for x in plus if x.strip() and not ok_pat.search(x)]
print('UNEXPLAINED additions:', unexplained)
