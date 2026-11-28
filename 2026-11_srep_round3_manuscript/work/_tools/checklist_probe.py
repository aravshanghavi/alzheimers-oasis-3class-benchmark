import re, os, sys
sys.stdout.reconfigure(encoding='utf-8')
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()
L = open(os.path.join(W, 'RESPONSE_TO_REVIEWERS_DRAFT.md'), encoding='utf-8').read()
spec = open(os.path.join(os.path.dirname(W), 'inputs', 'round3_spec', 'MANUSCRIPT_EDITS_ROUND3.md'), encoding='utf-8').read()
ab = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', t, re.S).group(1).strip()
i = spec.index('#### A1. Abstract')
a1 = spec[i:spec.index('\n####', i + 10)]
print('SPEC A1 block:\n', a1[:3500])
print('\nMANUSCRIPT ABSTRACT:\n', ab)
for p in ['clearest', '39 of 45']:
    for m in re.finditer(p, t):
        sec = list(re.finditer(r'\\(?:sub)*section\*?\{([^}]*)\}', t[:m.start()]))
        print(p, '|', sec[-1].group(1) if sec else 'preamble/abstract', '|', t[m.start() - 80:m.end() + 40].replace('\n', ' '))
add = t[t.index('subsubsection{Additional Experiments}'):t.index('subsubsection{Statistical Evaluation}')]
print('ResNet in Additional Experiments:', 'ResNet-50' in add)
print('ResNet in Model Architecture section:', 'ResNet-50' in t[t.index('\\section{Model Architecture}'):t.index('\\subsection{Proposed Method')])
print('letter forbidden words:', [(w, L[m.start() - 60:m.end() + 30].replace('\n', ' ')) for m in re.finditer(r'\b(best|first|novel|state of the art|proven)\b', L) for w in [m.group(0)]])
print('letter quoted section names:', sorted(set(x for x in re.findall(r'"([A-Z][A-Za-z ,:-]+)"', L))))
heads = set(re.findall(r'\\(?:sub)*section\*?\{([^}]*)\}', t))
print('quoted names that are headings:', sorted(set(x for x in re.findall(r'"([A-Z][A-Za-z ,:-]+)"', L)) & heads))
print('letter five-seeds contexts:', [L[m.start() - 70:m.end() + 40].replace('\n', ' ') for m in re.finditer(r'five (initialization )?seeds', L)])
print('manuscript Introduction has 39 of 45:', '39 of 45' in t[t.index('\\section{Introduction}'):t.index('\\section{Related Work}')])
