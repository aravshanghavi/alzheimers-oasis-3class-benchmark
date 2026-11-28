"""Decide which changes to apply from the blind audits, write auth records and the change report, apply with mh_pair."""
import json, os, subprocess, sys
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(W, '_audit')
C = json.load(open(os.path.join(A, 'changes.json'), encoding='utf-8'))
aud = json.load(open(os.path.join(A, 'clarity_audit.json'), encoding='utf-8'))
sal = json.load(open(os.path.join(A, 'salvage_audit.json'), encoding='utf-8'))
ok_dir = {'NARROWER', 'CORRECTION', 'LATERAL'}
use, held, auth = [], [], []
rows = []
for c in C:
    a = sal.get(c['id']) or aud.get(c['id'], {})
    v = a.get('verdict'); d = a.get('direction'); s = a.get('support')
    grammar = a.get('grammar_ok', True)
    if v in ('EDITORIAL', 'EMPHASIS') and grammar is not False:
        use.append(c['id']); status = 'APPLIED'
    elif v == 'SCIENCE' and d in ok_dir and s == 'SUPPORTED' and grammar is not False:
        use.append(c['id']); status = 'APPLIED (authorized integrity correction)'
        auth.append({'id': c['id'], 'source': 'independent review finding; ' + c['why'][:200], 'description': 'claim narrowed or corrected to the evidence record',
                     'before': None, 'after': None})
    else:
        held.append(c['id']); status = f'WITHHELD ({v}, {d}, {s}, grammar {grammar})'
    rows.append((c['id'], c['class'], v, d, s, status, c['before'], c['after'], c['why'], ('salvage audit' if c['id'] in sal else 'first audit')))
json.dump(auth, open(os.path.join(A, 'auth.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
py = os.path.join(W, '_tools', 'venv', 'Scripts', 'python.exe')
mh = os.path.join(W, '_tools', 'mh', 'mh_pair.py')
r = subprocess.run([py, mh, 'apply', os.path.join(W, 'main.tex'), os.path.join(A, 'changes.json'), '--use', ','.join(use),
                    '-o', os.path.join(A, 'pair', 'revised.tex'), '--log', os.path.join(A, 'pair', 'apply_log.json')], capture_output=True, text=True)
print(r.stdout, r.stderr)
with open(os.path.join(A, 'EDITORIAL_CHANGES.md'), 'w', encoding='utf-8') as f:
    f.write('# Phase 5A changes: review-driven corrections and audited editorial pass\n\n')
    f.write(f'{len(C)} proposed changes; {len(use)} applied; {len(held)} withheld ({", ".join(held) or "none"}). One further change (R15, dropping "as before") was withdrawn after the first audit.\n\n')
    f.write('Audits: `clarity_audit.json` (fresh-context auditor, no rationales given) and `salvage_audit.json` (second fresh auditor, 10 revised items). SCIENCE items were applied only if the auditor judged them NARROWER, CORRECTION or LATERAL and SUPPORTED by the evidence register; they are recorded as authorized changes in `auth.json`.\n\n')
    for (i, cls, v, d, s, st, b, a_, why, src) in rows:
        f.write(f'## {i}: {st}\n- proposed class: {cls}; audit ({src}): {v} {d or ""} {s or ""}\n- why: {why}\n- before: `{b}`\n- after: `{a_}`\n\n')
print('applied', len(use), 'withheld', held)
