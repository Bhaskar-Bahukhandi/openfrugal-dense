"""
Static validator for `paper/openfrugal_paper.tex` and `paper/references.bib`.

Checks:
  1. Balanced `{` and `}` braces (outside comments and `\\{` / `\\}` escapes)
  2. Matching `\\begin{env}` and `\\end{env}` pairs
  3. Every `\\cite{...}` / `\\citep{...}` / `\\citet{...}` key exists in `paper/references.bib`
  4. Every `\\ref{...}` / `\\eqref{...}` target resolves to a `\\label{...}`
  5. Every `\\includegraphics{...}` file exists relative to `paper/`

Usage:
  python paper/check_latex.py
"""
from __future__ import annotations

import os
import re
import sys

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_PATH = os.path.join(PAPER_DIR, "openfrugal_paper.tex")
BIB_PATH = os.path.join(PAPER_DIR, "references.bib")


def strip_comments(tex: str) -> str:
    out_lines = []
    for line in tex.splitlines():
        buf = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                buf.append(line[i:i + 2])
                i += 2
                continue
            if ch == "%":
                break
            buf.append(ch)
            i += 1
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


def main() -> int:
    with open(TEX_PATH, "r", encoding="utf-8") as fh:
        raw_tex = fh.read()
    with open(BIB_PATH, "r", encoding="utf-8") as fh:
        raw_bib = fh.read()

    tex = strip_comments(raw_tex)
    errors: list[str] = []

    # 1. Brace balance
    depth = 0
    i = 0
    while i < len(tex):
        if tex[i] == "\\" and i + 1 < len(tex) and tex[i + 1] in "{}":
            i += 2
            continue
        if tex[i] == "{":
            depth += 1
        elif tex[i] == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"Unmatched '}}' near offset {i}")
                break
        i += 1
    if depth != 0:
        errors.append(f"Unbalanced braces: remaining depth={depth}")

    # 2. Environment nesting
    env_stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^\}]+)\}", tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            env_stack.append(env)
        else:
            if not env_stack or env_stack[-1] != env:
                errors.append(f"Environment mismatch: \\end{{{env}}} vs stack {env_stack[-3:]}")
                break
            env_stack.pop()
    if env_stack:
        errors.append(f"Unclosed environments: {env_stack}")

    # 3. Citations vs BibTeX
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", raw_bib))
    cite_keys: set[str] = set()
    for m in re.finditer(r"\\cite[pt]?\{([^\}]+)\}", tex):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                cite_keys.add(k)
    missing_cites = sorted(cite_keys - bib_keys)
    if missing_cites:
        errors.append(f"Missing BibTeX keys: {missing_cites}")

    # 4. Labels and refs
    labels = set(re.findall(r"\\label\{([^\}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^\}]+)\}", tex))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        errors.append(f"Unresolved \\ref targets: {missing_refs}")

    # 5. Included graphics
    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^\}]+)\}", tex)
    missing_imgs = []
    for img in imgs:
        p = os.path.join(PAPER_DIR, img)
        if not os.path.exists(p):
            missing_imgs.append(img)
    if missing_imgs:
        errors.append(f"Missing figure files: {missing_imgs}")

    # 6. Stray markdown backticks and unescaped '&' outside alignment/tabular envs
    align_envs = {"tabular", "align", "align*", "bmatrix", "pmatrix", "cases"}
    env_d: list[str] = []
    for ln_no, ln in enumerate(tex.splitlines(), 1):
        for m in re.finditer(r"\\(begin|end)\{([^\}]+)\}", ln):
            if m.group(1) == "begin":
                env_d.append(m.group(2))
            elif env_d and env_d[-1] == m.group(2):
                env_d.pop()
        if "`" in ln and "``" not in ln and not re.search(r"(?:^|\s)`[A-Za-z]", ln):
            pass
        if "`" in ln and "``" not in ln:
            # Allow LaTeX opening single quote e.g. `foo' only if closed by '
            if not re.search(r"`[^`\n]+'", ln):
                errors.append(f"Stray markdown backtick at line {ln_no}: {ln[:80]}")
        in_align = any(e in align_envs for e in env_d) or any(
            f"\\begin{{{e}}}" in ln for e in align_envs
        )
        if (not in_align) and ("&" in ln.replace(r"\&", "")):
            errors.append(f"Unescaped '&' outside alignment env at line {ln_no}: {ln[:80]}")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"LaTeX validation PASSED: balanced braces & environments | "
        f"{len(cite_keys)}/{len(bib_keys)} citations resolved | "
        f"{len(refs)}/{len(labels)} refs resolved | "
        f"{len(imgs)}/{len(imgs)} figures found.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
