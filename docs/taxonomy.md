# Syntax: Syntax

The taxonomy links every traced requirement to the doc that owns it and the
test that holds it up.

## IDs: IDs

`<DOCNAME>_<HEADING>_<SUBHEADING>...`, UPPER_SNAKE_CASE, like a global constant.
The ID for this section is TAXONOMY_SYNTAX_IDS; a reader should not need the doc to know what it
means.

DOCNAME is the markdown file stem (UPPER_SNAKE); each segment is the heading
word before `:` slugged; the path is the ancestor hierarchy. A node at any
level of the heading hierarchy is addressable. No invented IDs: a `§ID` must
name a real tracked doc heading.

The registry is **docs-derived**: every tracked `SPEC.md` + `docs/**`
heading is a node; `extras/check_taxonomy_headings.py` enforces one-word
`Word: original` headings and repo-wide non-collision. Rename an ID (rename
the heading) when its rule changes meaning; update citations in one change.
Delete an ID (remove the heading) and every citation when its rule dies.

## Citation: Citation

The docs themselves form the registry; `extras/check_trace.py` derives it.
Code and tests cite a taxonomy ID inline; `§ID` goes on the test name line.

```
def test_flow_fill_claims_residuals(): # §ALLOCATION_ALLOCATION_AUCTION
```

Brief prose may follow. A test that cites an unknown ID fails the gate.
Code cites an ID in a one-line docstring or comment similarly.
Long function definitions keep the taxonomy on the line with the name
```
def process_all_the_things(  # §ALLOCATION_ALLOCATION_AUCTION §SPEC_SPECIFICATION_MANAGEMENT_TASKS
  int: start,
  ...
```

`Validates` is removed; use `§ID`. No hardcoded family list.

## Gate: Gate

Two scripts split the checks, and the docs are the one source of truth:

- `extras/check_taxonomy_headings.py` enforces `Word: original`, one-word
  headings, derives `<DOCNAME>_<HEADING>_<SUBHEADING>...` IDs, and rejects
  repo-wide collisions.
- `extras/check_trace.py` rejects malformed and duplicate IDs, rejects any
  test or `llama_packer/` public top-level unit with no `§ID`, rejects a
  citation absent from the registry, and rejects any `Validates` remnant.
  An `extras/` module cites its owning node once in the module docstring;
  per-function citations there are optional. `§ID` is read on the name line.

`extras/check_mutation.py` remains the separate mutation gate; it reads test
`§ID` citations, not a separate registry. `extras/check_no_comments.py` bans
code comments with a ratchet. The gates report drift; they never edit product
code.
