# Syntax: Syntax

The taxonomy links every traced requirement to the doc that owns it and the
test that holds it up.

## IDs: IDs

`<DOCNAME>_<HEADING>_<SUBHEADING>...`, UPPER_SNAKE_CASE, like a global constant.
The ID for this section is TAXONOMY_SYNTAX_ID; a reader should not need the doc to know what it
means.

A `USER` row states a demand and never cites a design ID.
A design row may cite the `USER` IDs it satisfies in its `Satisfies` column.
Rename an ID when its rule changes meaning; update the owner doc, registry, tests and code in
one change. Delete an ID and every citation when its rule dies.

## Citation: Citation

The docs themselves form the registry as described in IDs.
`Owner` (a doc path plus section), `Satisfies`, `Requirement` and `Tests`.

Code and tests use inline citations by taxonomy ID
```
def test_flow_fill_claims_residuals(): # §ALLOCATION_ALLOCATION_AUCTION
```

brief prose may follow. Other tests may cite a doc section until they are traced
A test that cites an unknown ID fails the gate

Code cites an ID in a one-line docstring or comment similarly.
Long function definitions should keep the taxonomy on the line with the name
```
def process_all_the_things(  # §FLOW_PROCESS_START §FLOW_PROCESS_END §FLOW_THINGS_PROCESSING
  int: start,
  ...
```

## Gate: Gate

`python extras/check_trace.py` checks every registry row:

1. a unique, well-formed ID with a known family prefix and no banned token;
2. an `Owner` file and section that resolve;
3. at least one named test, and every named test exists;
4. every named test cites that exact ID;
5. no test cites an ID absent from the registry;
6. `docs/requirement-index.md` matches the generated index.

`extras/check_trace.py --write` regenerates the index. The gate reports drift;
it never edits product code. `extras/check_mutation.py` remains the separate
mutation gate.
