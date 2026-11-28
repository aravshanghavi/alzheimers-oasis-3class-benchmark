import re, os, hashlib, csv
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
b = open(os.path.join(W, 'planB', 'main.tex'), encoding='utf-8').read().split('\\begin{document}')[1]
for kind in ('Table', 'Fig.'):
    seen = []
    for m in re.finditer(r'Supplementary %ss?~S(\d+)(?: and~S(\d+))?' % re.escape(kind), b):
        for g in m.groups():
            if g and g not in seen:
                seen.append(g)
    print(kind, 'first-citation order in main text:', seen)
s = open(os.path.join(W, 'planB', 'supplementary.tex'), encoding='utf-8').read()
t = re.sub(r'\\[{}%]', '', re.sub(r'(?<!\\)%.*', '', s))
print('supp brace balance', t.count('{') - t.count('}'))
print('supp begin/end balanced', sorted(re.findall(r'\\begin\{([^}]*)\}', s)) == sorted(re.findall(r'\\end\{([^}]*)\}', s)))
man = {r['file']: r['md5'] for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.dirname(W)), '2026-11_srep_round3_figures', 'FIGURE_MANIFEST.csv'), encoding='utf-8'))}
for p in re.findall(r'includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', s):
    ok = hashlib.md5(open(os.path.join(W, p), 'rb').read()).hexdigest() == man.get(p)
    print('supp figure', p, 'md5 ok' if ok else 'MD5 MISMATCH')
body = re.sub(r'\$[^$]*\$', '', s.split('\\begin{document}')[1])
print('supp dashes', [m.group(0) for m in re.finditer(r'\u2014|\u2013|(?<![-\\{a-z0-9])--(?!-)', body)])
print('supp first person', re.findall(r'\b(?:[Ww]e|[Oo]ur|us)\b', body))
print('supp floats', len(re.findall(r'\\begin\{table', s)), 'tables,', len(re.findall(r'\\begin\{figure\}', s)), 'figures')
caps = re.findall(r'\\caption\{', s)
print('supp captions', len(caps))
