"""Remove selected comments/docstrings; preserve everything else. UTF-8 safe (char-accurate).
tokenize -> char cols; ast -> UTF-8 byte cols (converted per line). Insert 'pass' if removing only body stmt.
"""
import ast, io, json, sys, tokenize

def bcol_to_ccol(line: str, bcol: int) -> int:  # §DEVELOPMENT_CODEBASE_COMMENTS
    return len(line.encode("utf-8")[:bcol].decode("utf-8"))

def spans_for(src: str, hash_lines: set[int], doc_lines: set[int], offsets: list[int], srclines: list[str]):  # §DEVELOPMENT_CODEBASE_COMMENTS
    spans = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT and tok.start[0] in hash_lines:
            sl, sc = tok.start; el, ec = tok.end
            start = offsets[sl-1] + sc; end = offsets[el-1] + ec
            line_start = src.rfind("\n", 0, start) + 1
            prefix = src[line_start:start]
            if prefix.strip() == "":
                end2 = end
                if end2 < len(src) and src[end2] == "\n": end2 += 1
                spans.append((line_start, end2, ""))
            else:
                trimmed = start
                while trimmed > line_start and src[trimmed-1] in (" ", "\t"):
                    trimmed -= 1
                spans.append((trimmed, end, ""))
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if not body: continue
            first = body[0]
            if not (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)): continue
            if first.lineno not in doc_lines: continue
            sl = first.lineno; el = first.end_lineno
            sc = bcol_to_ccol(srclines[sl-1], first.col_offset)
            ec = bcol_to_ccol(srclines[el-1], first.end_col_offset)
            start = offsets[sl-1] + sc; end = offsets[el-1] + ec
            replacement = ""
            is_scope = isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            if is_scope and len(body) == 1: replacement = "pass"
            line_start = src.rfind("\n", 0, start) + 1
            prefix = src[line_start:start]
            nl_pos = src.find("\n", end)
            after_end = src[end: nl_pos if nl_pos != -1 else len(src)]
            if prefix.strip() == "" and after_end.strip() == "" and not replacement:
                start = line_start; end = (nl_pos + 1) if nl_pos != -1 else len(src)
            spans.append((start, end, replacement))
    return spans

def apply_spans(src: str, spans) -> str:  # §DEVELOPMENT_CODEBASE_COMMENTS
    spans = sorted(spans, key=lambda s: (s[0], s[1]), reverse=True)
    last = len(src) + 1
    for s, e, rep in spans:
        if e > last: continue
        src = src[:s] + rep + src[e:]; last = s
    return src

def process(src: str, hash_lines, doc_lines) -> str:  # §DEVELOPMENT_CODEBASE_COMMENTS
    srclines = src.splitlines(keepends=True)
    offsets = [0]
    for l in srclines: offsets.append(offsets[-1] + len(l))
    return apply_spans(src, spans_for(src, hash_lines, doc_lines, offsets, srclines))

def main():  # §DEVELOPMENT_CODEBASE_COMMENTS
    items = json.load(open(sys.argv[1]))
    root = sys.argv[2] if len(sys.argv) > 2 else "/mnt/pool/tools/llama"
    by_file = {}
    for it in items: by_file.setdefault(it["file"], []).append(it)
    for f, its in by_file.items():
        path = f"{root}/{f}"
        src = open(path, encoding="utf-8").read()
        hash_lines = {i["line"] for i in its if i["kind"] == "hash"}
        doc_lines = {i["line"] for i in its if i["kind"] == "docstring"}
        out = process(src, hash_lines, doc_lines)
        ast.parse(out)
        open(path, "w", encoding="utf-8").write(out)

if __name__ == "__main__":
    main()
