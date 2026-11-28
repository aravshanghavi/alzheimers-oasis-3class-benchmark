"""Check every italic quotation in RESPONSE_TO_REVIEWERS_DRAFT.md against Plan A main.tex, word for word."""
import os, re
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tex = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()
L = open(os.path.join(W, 'RESPONSE_TO_REVIEWERS_DRAFT.md'), encoding='utf-8').read()


def plain(t):
    t = re.sub(r'(?<!\\)%.*', '', t)
    t = re.sub(r'\s*\\cite\{[^}]*\}', ' [CITE]', t)
    t = t.replace('{,}', ',').replace('\\%', '%').replace('~', ' ').replace('$', '').replace('\\geq', '≥').replace('\\pm', '±')
    t = re.sub(r'\\(?:textit|emph|textbf)\{([^}]*)\}', r'\1', t)
    return re.sub(r'\s+', ' ', t)


P = plain(tex)
quotes = re.findall(r'\*"([^"*]+)"\*', L)
for q in quotes:
    qn = re.sub(r'\s*\[[^\]]*et al\.\]', ' [CITE]', q)
    qn = re.sub(r'\s+', ' ', qn).strip()
    ok = qn in P
    if not ok:
        # find the closest manuscript sentence by longest common prefix
        words = qn.split()
        k = len(words)
        while k > 3 and ' '.join(words[:k]) not in P:
            k -= 1
        i = P.find(' '.join(words[:k]))
        print('MISMATCH after %d of %d words:\n  letter:     %s\n  manuscript: %s\n' % (k, len(words), qn, P[i:i + len(qn) + 80]))
    else:
        i = P.index(qn)
        print('MATCH: %s\n  continues: %r\n' % (qn[:110], P[i + len(qn):i + len(qn) + 60]))
