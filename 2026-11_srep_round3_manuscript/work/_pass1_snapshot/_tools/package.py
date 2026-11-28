"""Build work/overleaf_upload: only what main.tex needs, plus the figures tree. Prints MD5s."""
import os, shutil, hashlib, re
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(W, 'overleaf_upload')
if os.path.exists(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)
# main.tex needs only the class and the bib; it uses \bibliographystyle{IEEEtran} and IEEEabrv.bib, which Overleaf
# provides. wlscirep.cls references no image files, and naturemag-doi.bst / jabbrv* are not used by main.tex.
files = ['main.tex', 'sample.bib', 'wlscirep.cls']
for f in files:
    shutil.copy2(os.path.join(W, f), os.path.join(OUT, f))
src = open(os.path.join(W, 'main.tex'), encoding='utf-8').read()
used = set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', src))
# copy the whole figures tree (spec: upload overleaf/figures as figures/), including the PDFs for separate upload
shutil.copytree(os.path.join(W, 'figures'), os.path.join(OUT, 'figures'))
for root, _, fs in os.walk(OUT):
    for f in sorted(fs):
        p = os.path.join(root, f)
        rel = os.path.relpath(p, OUT).replace('\\', '/')
        flag = '' if not rel.startswith('figures/') else ('  (used)' if rel in used else '  (not referenced by main.tex)')
        print(hashlib.md5(open(p, 'rb').read()).hexdigest(), rel + flag)
