import sys
p = 'main.tex'
s = open(p, encoding='utf-8').read()
a = '\\label{sec:robustness}\n\n'
b = '\\begin{table}[t]\n\\centering\n\\small\n\\caption{Participant-level performance per test fold'
assert s.count(a) == 1 and s.count(b) == 1, (s.count(a), s.count(b))
i = s.index(a) + len(a)
j = s.index(b)
old = s[i:j]
assert 'fig_variance_decomposition' in old and 'Both data-partition variability' in old
s = s[:i] + open('_tools/r7_new.txt', encoding='utf-8').read() + s[j:]
pt = s.index('\\label{tab:perfold}')
e = s.index('\\end{table}\n', pt) + len('\\end{table}\n')
s = s[:e] + open('_tools/r7_arch.txt', encoding='utf-8').read() + s[e:]
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print('ok')
