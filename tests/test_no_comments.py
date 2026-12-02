"""The comment ratchet treats Sphinx doc-comments as documentation."""
from __future__ import annotations

import importlib.util
from pathlib import Path

EXTRAS = Path(__file__).resolve().parents[1] / "extras"
_spec = importlib.util.spec_from_file_location(
    "no_comments_lint", EXTRAS / "check_no_comments.py")
no_comments = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(no_comments)


def _hits(tmp_path, source):
    path = tmp_path / "m.py"
    path.write_text(source)
    return no_comments.count_comments(path)


def test_sphinx_doc_comments_are_allowed(tmp_path):  # §DEVELOPMENT_CODEBASE_COMMENTS
    hits = _hits(tmp_path, '''\
x = 1  #: trailing single-line doc
#: leading doc
#: continued doc
y = 2
z = 3
"""post-definition attribute docstring"""
''')
    assert hits == []


def test_a_plain_comment_is_counted(tmp_path):  # §DEVELOPMENT_CODEBASE_COMMENTS
    assert _hits(tmp_path, "x = 1  # explain\n") == [(1, "# explain")]


def test_trailing_doc_comment_does_not_open_a_block(tmp_path):  # §DEVELOPMENT_CODEBASE_COMMENTS
    assert _hits(tmp_path, "x = 1  #: doc\n# plain\n") == [(2, "# plain")]
