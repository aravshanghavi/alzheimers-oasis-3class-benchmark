# What is in this folder (28 Nov 2026)

**A** is Plan A, the version to submit: all 19 tables and figures stay in the main text. **Upload this folder's contents to Overleaf as they are.** Either create a new project, or empty your existing project first, then upload. Then compile twice.
- `main.tex` is the manuscript, and `sample.bib` the references.
- `wlscirep.cls` is the Scientific Reports class. `jabbrv.sty` and the two `jabbrv-ltwa-*.ldf` files are needed by the class to abbreviate journal names. Keep them at the top level, next to `main.tex`.
- `figures\` holds every image `main.tex` uses. `figures\new_round3\` also holds a PDF of each new figure, for the journal's separate figure upload.
- `IEEEtran.bst` and `IEEEabrv.bib` are not included. Overleaf already has them.

**B** is Plan B, a draft kept for comparison: 8 display items in the main text, the rest in `supplementary.tex`. It uploads the same way. On Overleaf, set `main.tex` as the main document, then compile `supplementary.tex` separately (Menu, Main document) to get the Supplementary Information PDF.

**LETTER**
- `RESPONSE_TO_REVIEWERS_DRAFT.md`: the response letter draft. Every response is the agreed proposed text. Numbers follow Plan A. `[p. X, l. Y]` marks where page and line numbers go after compiling.
- `RESPONSE_QUOTE_SYNC.md`: every quote and claim in the letter, checked against the manuscript.
- `LETTER_CHECKLIST_RESULT.md`: the letter's checklist, ticked.

**REPORTS**
- `CHANGELOG_PASS2.md`: every change, where it is, and how it was checked.
- `VERIFICATION_REPORT_PASS2.md`: the check results.
- `OPEN_ITEMS_PASS2.md`: what is still yours to do.

Not compiled: no LaTeX is installed on this computer, so the first real compile is on Overleaf.
