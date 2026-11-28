import re, os, sys, itertools
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()
old = open(os.path.join(W, '_pass1_snapshot', 'main.tex'), encoding='utf-8').read()
body = t.split('\\begin{document}')[1]
print('--- effective exponent mentions (C17)')
for m in re.finditer(r'effective (exponent|gamma|\$\\gamma)|\b1\.90\b|\b2\.69\b|\b2\.73\b|\b2\.694\b|\b1\.88\b', body):
    s = body[max(0, m.start() - 170):m.end() + 90].replace('\n', ' ')
    print('*', m.group(0), '||', s)
    print()


def cites(s):
    return {k.strip() for c in re.findall(r'\\cite\{([^}]*)\}', s) for k in c.split(',')}


print('cites lost', cites(old) - cites(t), 'gained', cites(t) - cites(old))
print('song2026hfca count', len(re.findall(r'song2026hfca', body)))
print('refs to sec:discussion_*', re.findall(r'\\ref\{(sec:discussion[^}]*)\}', t))
i = t.index('and against a permuted-label null of 19 retrained replicates.')
print('--- Intro end:', repr(t[i - 80:i + 140]))
