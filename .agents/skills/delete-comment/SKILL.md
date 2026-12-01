---
name: delete-comment
description: Repeatable sweep to categorize every code comment (tautology / excuse / stale / decision record) and act — delete tautology+stale, delete excuse; decision records are not mass-moved to ADRs; keep tool directives + taxonomy citations. Use for a comment-cleanup PR or re-running the comment ratchet.
---

# delete-comment

Repo comment policy (`docs/development.md` §Comments, `docs/taxonomy.md`):
no inline comments; one-line docstring or taxonomy citation instead;
non-obvious decisions go in `docs/adr/`. Enforced by ratchet
`python extras/check_no_comments.py`.

## Categorize every comment first

1. Extract ground truth (every `#` token + every docstring, file+line):
   tokenize/ast; don't regex raw source.
2. Label each exactly one:
   - **tautology** — adds nothing beyond code/test/name; restates next line;
     section banner; restates a SPEC/doc requirement; docstring repeating
     name/signature.
   - **excuse** — justifies hacky/workaround/broken code ("hack",
     "workaround", "for now", "XXX", "FIXME", silence-error, apology).
   - **stale** — references code/impl no longer relevant; removed symbol;
     "previously"; `file.py:123`; `PR #12`; `SPEC 305`-style numeric ref
     (repo bans; use taxonomy ID / `SPEC §section`); contradicts current
     code; obsolete version/date.
   - **decision-record** — non-obvious invariant/constraint/quirk a future
     editor could violate; why X not Y; ordering/correctness; external
     quirk; known limitation; fail-open/fail-closed; "defensive".
3. **Never delete / never count as comment**: shebang; tool directives
   (`# noqa`, `# type:`, `# pragma`, `# nosec`, `# fmt`, `# pylint`, `# mypy`,
   `# ruff`, `# flake8`, `# coding`, `# isort`, `# nocover`, `# pyright`);
   taxonomy citations (`# Validates: ID`, `(USER|ARCH|FLOW|DEPLOY)_...`,
   `SPEC §…`, `SPEC.md`, `docs/…`, `SPEC.md, 'Section'`, `docs/…, 'Section'`);
   required test `# Validates:` (`extras/check_trace.py`).
4. Provide **taxonomy citations** for code lacking them (one-line docstring
   or allowlisted comment; ID or `SPEC §section`/`docs/… §section`; glue
   code may cite a broad requirement; don't invent registry IDs —
   `python extras/check_trace.py` verifies).

## Act

- **tautology / stale:** delete.
- **excuse:** delete. (No tracker issue is created; fix the underlying
  hacky implementation separately. Verify a real excuse before deleting —
  classifier noise labels informative comments `excuse`.)
- **decision-record:** no mandatory move to ADR; don't mass-create or
  mass-delete. Classifier is noisy (informative ≠ decision; ~99% spam in
  this repo). Best homes, in order: leave a concise informative comment or
  one-line docstring; convert to a taxonomy citation into `SPEC.md`/
  `docs/` (existing ID or §section; no invented IDs); relocate rationale
  to an implementation-level doc or git commit message; optional curated
  `docs/adr/NNNN-*.md` (`template.md`, index `docs/adr/README.md`). Cite
  symbol names + taxonomy, not line numbers. **First verify against the
  call site and live branch — don't blindly trust a label.** Never lose
  non-obvious truth silently.
- **Ambiguous:** keep; ratchet allows.

## Apply safely

Use `python extras/strip_comments.py ITEMS.json ROOT` — `ITEMS.json` list of
`{file,line,kind,text}`, `kind`=`hash`|`docstring`. It is **UTF-8 exact**
(tokenize→char cols, ast→byte cols converted per line; operates on bytes
correctly; no hand regex on source), drops full-line/trailing `#`, drops
docstring spans, inserts `pass` when a docstring was a scope's only body
statement, `ast.parse`-checks output before writing, applies spans
atomically per file. **Conservative default in this repo:** delete only
when independent passes agree `tautology`/`stale` and unprotected.

## Verify

```
python -m pytest tests/ -q
python extras/check_trace.py        # taxonomy gate (1,164 traced tests)
python extras/check_mutation.py     # mutation gate
python extras/check_no_comments.py  # comment ratchet
git diff                            # only comment/docstring removals + pass + citation adds
```

## Ratchet / lint rule

`extras/check_no_comments.py` (CI step `No new code comments (ratchet)`):
non-allowlisted `#` count per file ≤ `extras/comment_baseline.json`; new
file → 0; `--update-baseline` regenerates after a cleanup; reduction
always passes. Docstrings aren't comments. On violation it prints every
offending `file:line: text`, not just counts.

**Allow a specific comment:** `# comment-lint: allow` on it; or docstring;
or taxonomy citation; or `--update-baseline`; or extend `allowed()`.
Remember `git ls-files`:
commit new files first or `--update-baseline` before committing.

## Estimate shed

Re-run the extractor before/after; count comment+docstring lines.
