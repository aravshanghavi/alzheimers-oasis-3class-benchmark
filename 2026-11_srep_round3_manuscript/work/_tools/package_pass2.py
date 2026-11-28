"""Pass 2, prompt Section 9: assemble C:\\Users\\aravs\\Downloads\\work\\ (A, B, LETTER, REPORTS) and run the reference check.
Copies only. Never deletes: an existing non-empty Downloads\\work is renamed to work_previous_<YYYYMMDD-HHMM>."""
import csv, datetime, hashlib, os, re, shutil, sys

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.dirname(W)
ROOT = os.path.dirname(MS)
FIG = os.path.join(ROOT, '2026-11_srep_round3_figures', 'overleaf', 'figures')
MAN = {r['file']: r['md5'] for r in csv.DictReader(open(os.path.join(ROOT, '2026-11_srep_round3_figures', 'FIGURE_MANIFEST.csv'), encoding='utf-8'))}
SEP = os.path.join(MS, 'inputs', '30sep_submission')
DL = r'C:\Users\aravs\Downloads\work'
CLASS_SUPPORT = ['wlscirep.cls', 'jabbrv.sty', 'jabbrv-ltwa-all.ldf', 'jabbrv-ltwa-en.ldf']  # wlscirep.cls line 211: \RequirePackage{jabbrv}
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
out = []

if os.path.isdir(DL) and os.listdir(DL):
    new = DL + '_previous_' + datetime.datetime.now().strftime('%Y%m%d-%H%M')
    os.rename(DL, new)
    out.append('renamed existing folder to ' + new)
os.makedirs(DL, exist_ok=True)


def figs_of(*texs):
    paths = []
    for t in texs:
        for p in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', re.sub(r'(?<!\\)%.*', '', t)):
            paths.append(p)
    return paths


def build(name, texfiles):
    d = os.path.join(DL, name)
    os.makedirs(d)
    texts = []
    for src, dst in texfiles:
        shutil.copy2(src, os.path.join(d, dst))
        texts.append(open(src, encoding='utf-8').read())
    shutil.copy2(os.path.join(W, 'sample.bib'), os.path.join(d, 'sample.bib'))
    for f in CLASS_SUPPORT:
        shutil.copy2(os.path.join(SEP, f), os.path.join(d, f))
    used = figs_of(*texts)
    extra_pdf = []
    for p in used:
        rel = p[len('figures/'):]
        assert p.startswith(('figures/unchanged_30sep/', 'figures/new_round3/')), p
        os.makedirs(os.path.join(d, os.path.dirname(p)), exist_ok=True)
        shutil.copy2(os.path.join(FIG, *rel.split('/')), os.path.join(d, *p.split('/')))
        assert md5(os.path.join(d, *p.split('/'))) == MAN[p], 'MD5 mismatch ' + p
        if p.startswith('figures/new_round3/'):
            pdf = p[:-4] + '.pdf'
            shutil.copy2(os.path.join(FIG, *pdf[len('figures/'):].split('/')), os.path.join(d, *pdf.split('/')))
            assert md5(os.path.join(d, *pdf.split('/'))) == MAN[pdf], 'MD5 mismatch ' + pdf
            extra_pdf.append(pdf)
    out.append('%s: %d .tex, %d figure files used (MD5 match manifest), %d PDFs for separate upload' % (name, len(texfiles), len(used), len(extra_pdf)))
    # reference check: every \includegraphics, \input, \bibliography and local \usepackage resolves inside the folder
    unresolved = []
    for t in texts:
        t = re.sub(r'(?<!\\)%.*', '', t)
        for p in figs_of(t):
            if not os.path.isfile(os.path.join(d, *p.split('/'))):
                unresolved.append(p)
        for p in re.findall(r'\\(?:input|include)\{([^}]*)\}', t):
            q = p if p.endswith('.tex') else p + '.tex'
            if not os.path.isfile(os.path.join(d, q)):
                unresolved.append(q)
        for b in re.findall(r'\\bibliography\{([^}]*)\}', t):
            for k in b.split(','):
                k = k.strip()
                if k == 'IEEEabrv':
                    continue  # provided by Overleaf (prompt Section 9)
                if not os.path.isfile(os.path.join(d, k + '.bib')):
                    unresolved.append(k + '.bib')
        cls = re.search(r'\\documentclass(?:\[[^\]]*\])?\{([^}]*)\}', t).group(1)
        if not os.path.isfile(os.path.join(d, cls + '.cls')):
            unresolved.append(cls + '.cls')
        for pk in re.findall(r'\\(?:usepackage|RequirePackage)(?:\[[^\]]*\])?\{([^}]*)\}', t):
            for k in pk.split(','):
                if os.path.isfile(os.path.join(SEP, k.strip() + '.sty')) and not os.path.isfile(os.path.join(d, k.strip() + '.sty')):
                    unresolved.append(k.strip() + '.sty')
    cls_t = open(os.path.join(d, 'wlscirep.cls'), encoding='utf-8').read()
    for pk in re.findall(r'\\(?:usepackage|RequirePackage)(?:\[[^\]]*\])?\{([^}]*)\}', re.sub(r'(?<!\\)%.*', '', cls_t)):
        for k in pk.split(','):
            if os.path.isfile(os.path.join(SEP, k.strip() + '.sty')) and not os.path.isfile(os.path.join(d, k.strip() + '.sty')):
                unresolved.append(k.strip() + '.sty (from class)')
    root_imgs = [f for f in os.listdir(d) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.pdf', '.eps'))]
    out.append('%s: unresolved references %s; image files at folder root %s' % (name, unresolved or 'none', root_imgs or 'none'))
    if unresolved or root_imgs:
        sys.exit('STOP: ' + name + ' ' + str(unresolved) + str(root_imgs))


build('A', [(os.path.join(W, 'main.tex'), 'main.tex')])
build('B', [(os.path.join(W, 'planB', 'main.tex'), 'main.tex'), (os.path.join(W, 'planB', 'supplementary.tex'), 'supplementary.tex')])
os.makedirs(os.path.join(DL, 'LETTER'))
for f in ('RESPONSE_TO_REVIEWERS_DRAFT.md', 'RESPONSE_QUOTE_SYNC.md', 'LETTER_CHECKLIST_RESULT.md'):
    shutil.copy2(os.path.join(W, f), os.path.join(DL, 'LETTER', f))
os.makedirs(os.path.join(DL, 'REPORTS'), exist_ok=True)
for f in ('CHANGELOG_PASS2.md', 'VERIFICATION_REPORT_PASS2.md', 'OPEN_ITEMS_PASS2.md', 'README.md'):
    p = os.path.join(W, 'pass2_reports', f)
    if os.path.isfile(p):
        shutil.copy2(p, os.path.join(DL, 'REPORTS', f))
for root, dirs, files in os.walk(DL):
    for f in files:
        p = os.path.join(root, f)
        out.append('  %s  %s' % (md5(p), os.path.relpath(p, DL)))
print('\n'.join(out))
