import re, os
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()
a = s.split('\\begin{abstract}')[1].split('\\end{abstract}')[0]
plain = re.sub(r'\$([^$]*)\$', lambda m: m.group(1).replace('\\%', '%'), a).strip()
print('whitespace words:', len(plain.split()))
print(plain)
