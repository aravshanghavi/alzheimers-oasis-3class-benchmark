"""Build RESPONSE_TO_REVIEWERS_DRAFT.md from inputs/round3_spec/RESPONSE_LETTER_ROUND3.md (prompt Section 8).
Copies the letter to the editor, the summary of changes, the additional-experiments table, each reviewer and editor
comment (verbatim) and its Proposed response (verbatim). Arav-only fields, the strategy, the checklist and the optional
note to the editor (spec Section 8) are left out. LaTeX labels become Plan A numbers (source order; not compiled).
"""
import os, re, sys

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = os.path.join(os.path.dirname(W), 'inputs', 'round3_spec', 'RESPONSE_LETTER_ROUND3.md')
s = open(SPEC, encoding='utf-8').read()
log = []

NUM = {'tab:eval_designs': 'Table 1', 'tab:subject_distribution': 'Table 2', 'tab:cohort': 'Table 3',
       'tab:loss_objectives': 'Table 4', 'tab:training_config': 'Table 5', 'tab:main_results': 'Table 6',
       'tab:calibration': 'Table 7', 'tab:variability_sources': 'Table 8', 'tab:regenerated': 'Table 9',
       'tab:perfold': 'Table 10', 'tab:architecture': 'Table 11',
       'fig:augmentation_panel_demented': 'Figure 1', 'fig:floors': 'Figure 2', 'fig:null_perclass': 'Figure 3',
       'fig:curves': 'Figure 4', 'fig:reliability': 'Figure 5', 'fig:gamma_ladder': 'Figure 6',
       'fig:confusion_pooled': 'Figure 7', 'fig:partition_seed_spread': 'Figure 8'}


def between(a, b, text=s):
    i = text.index(a) + len(a)
    j = text.index(b, i)
    return text[i:j]


def quote_block(text):
    """Return the contiguous '>' blockquote lines (prefix removed), keeping blank '>' lines."""
    lines = text.strip('\n').split('\n')
    out = []
    started = False
    for l in lines:
        if l.startswith('>'):
            started = True
            out.append(l[1:].lstrip(' ') if l.strip() != '>' else '')
        elif started:
            break
    return '\n'.join(out).strip('\n')


def comment_and_response(sec_text, resp_marker='**Proposed response'):
    c = quote_block(between('**Comment (verbatim):**', '\n**', sec_text) if '**Comment (verbatim):**' in sec_text else
                    between('**Comment (verbatim, editor\'s letter):**', '\n**', sec_text))
    k = sec_text.index(resp_marker)
    k = sec_text.index('\n', k)
    r = quote_block(sec_text[k:])
    return c, r


def relabel(text):
    # plural pair first
    text = text.replace('Tables `tab:variability_sources`, `tab:regenerated`', 'Tables 8 and 9')
    for lab, num in NUM.items():
        kind, n = num.split()
        text = re.sub(r'(?:new )?(?:Table|Figure)s? `%s`' % re.escape(lab),
                      lambda m: ('new ' if m.group(0).startswith('new ') else '') + num, text)
        text = text.replace('`%s`' % lab, num)
    return text


secs = {}
for key, a, b in [('editor_letter', '## 2. Letter to the editor (proposed)', '**Why this letter:**'),
                  ('summary', '### 3.1 Summary of changes', '### 3.2 Additional experiments'),
                  ('experiments', '### 3.2 Additional experiments (required by the journal)', '\n---'),
                  ('R2.1', '### R2.1', '**Where in the manuscript:**'),
                  ('R1.open', '## 5. Reviewer 1', '### R1.1'),
                  ('R1.1', '### R1.1', '**Where in the manuscript:**'),
                  ('R1.2', '### R1.2', '\n---'),
                  ('R1.3', '### R1.3', '**Where in the manuscript:**'),
                  ('R1.4', '### R1.4', '**Why this version:**'),
                  ('R1.5', '### R1.5', '**Where in the manuscript:**'),
                  ('editor', '## 6. Editor\'s comments', '\n---')]:
    secs[key] = between(a, b)

title_line = re.search(r'^"(.+)"$', s, re.M).group(1)
md = []
md.append('# Response to the editor and reviewers (DRAFT)\n')
md.append('Scientific Reports submission c2393356-e281-4bd5-83a5-d1ff9e275007  \n"%s"\n' % title_line)
md.append('> Draft built on 28 Nov 2026 from the response-letter specification. Every response below is the specification\'s "Proposed response", copied verbatim; it is final only when Arav approves it. Table and figure numbers follow Plan A, counted from the LaTeX source in order of appearance (the paper was not compiled). Page and line numbers are left as `[p. X, l. Y]` placeholders, to be filled from the compiled PDF.\n')
md.append('---\n\n## Letter to the editor\n')
md.append(relabel(quote_block(secs['editor_letter'])) + '\n')
md.append('---\n\n## Summary of changes\n')
summ = quote_block(secs['summary'])
ph = 'with new tables and a new figure [numbers after compilation]'
assert summ.count(ph) == 1
summ = summ.replace(ph, 'with new Tables 8, 9 and 11 and new Figure 8')
log.append('Summary of changes: "[numbers after compilation]" filled as "new Tables 8, 9 and 11 and new Figure 8" (Plan A source order).')
md.append(relabel(summ) + '\n')
md.append('## Additional experiments\n')
ex = secs['experiments']
intro = quote_block(ex)
table = '\n'.join(l for l in ex.split('\n') if l.startswith('|'))
note = quote_block(ex[ex.index(table.split('\n')[-1]) + len(table.split('\n')[-1]):])
md.append(intro + '\n\n' + relabel(table) + '\n\n' + note + '\n')
md.append('---\n\n## Reviewer 2\n')
c, r = comment_and_response(secs['R2.1'])
md.append('### Comment 1\n\n**Comment:**\n\n' + '\n'.join('> ' + l if l else '>' for l in c.split('\n')) + '\n\n**Response:**\n\n' + relabel(r) + '\n')
md.append('---\n\n## Reviewer 1\n')
op = quote_block(secs['R1.open'])
op = op.replace('**Opening line for Reviewer 1 (proposed):** ', '')
md.append(op + '\n')
for i, k in enumerate(['R1.1', 'R1.2', 'R1.3', 'R1.4', 'R1.5'], 1):
    c, r = comment_and_response(secs[k])
    md.append('### Comment %d\n\n**Comment:**\n\n' % i + '\n'.join('> ' + l if l else '>' for l in c.split('\n')) + '\n\n**Response:**\n\n' + relabel(r) + '\n')
md.append('---\n\n## Editor\n')
c, r = comment_and_response(secs['editor'])
md.append('**Comment:**\n\n' + '\n'.join('> ' + l if l else '>' for l in c.split('\n')) + '\n\n**Response:**\n\n' + relabel(r) + '\n')
out = '\n'.join(md)

# page/line placeholders after each italic manuscript quotation (quoted text set in *...* starting with a capital and ending in punctuation)
n_q = 0
def addpl(m):
    global n_q
    n_q += 1
    return m.group(0) + ' [p. X, l. Y]'
out = re.sub(r'\*"[^*]+"\*|\*(?:When|Splitting|No external)[^*]+\*', addpl, out)
log.append('page/line placeholders added after %d italic quotations' % n_q)
# pass 3 (Arav, 28 Nov): keep the letter's paraphrases in step with the narrowed manuscript wording
SYNC = [
    ('without detectably changing what the models learn about older participants.',
     "without detectably changing the models' accuracy on older participants."),
    ('and the match with normalized brain volume suggests, without showing, that they read global atrophy. Whether that atrophy signal is specific to',
     'and the macro AUROC reached by normalized brain volume alone is consistent with their reading global atrophy, without showing which features they use. Whether any such signal is specific to'),
]
for a, b in SYNC:
    assert out.count(a) == 1, a
    out = out.replace(a, b)
    log.append('synced paraphrase: ' + b[:70])
left = re.findall(r'`(?:tab|fig):[^`]+`', out)
assert not left, left
for bad in ['What kind of comment', 'What we did', 'Why this is the right', 'What our experiments mean', 'ARAV DECIDES', 'Option 1', 'Risk register']:
    assert bad not in out, bad
dash = re.findall(r'[–—]', out)
dest = sys.argv[1] if len(sys.argv) > 1 else os.path.join(W, 'RESPONSE_TO_REVIEWERS_DRAFT.md')
open(dest, 'w', encoding='utf-8', newline='\n').write(out)
print('written', dest, len(out.split()), 'words; dashes:', len(dash))
print('\n'.join(log))
