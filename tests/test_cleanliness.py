"""Automated Repository Cleanliness & Cryptographic `gfn/` Code-Freeze Guard (`tests/test_cleanliness.py`).

Enforces:
  1. Only the declared top-level files and directories exist in the release root.
  2. Zero versioned, scratch, backup, or log filenames (`v1..v12`, `attempt`, `fix`, `tmp`, `bak`,
     `draft`, `old`, `debug`, `patch`, `*.log`) exist anywhere in the tree.
  3. `benchmarks/` imports only the public `gfn` API (zero private `gfn._*` solver leakage).
  4. Every file in `gfn/` matches its frozen SHA-256 digest bit-for-bit.
"""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_ROOT_ENTRIES: frozenset[str] = frozenset(
    {
        ".github",
        ".gitignore",
        ".nojekyll",
        ".zenodo.json",
        "BLOG_STORY.md",
        "CITATION.cff",
        "LICENSE",
        "NOTICE",
        "PAPER.md",
        "PAPER.pdf",
        "PAPER.tex",
        "README.md",
        "SECURITY.md",
        "benchmarks",
        "demo",
        "docs",
        "examples",
        "gfn",
        "index.html",
        "pyproject.toml",
        "tests",
    }
)

TRANSIENT_CACHE_NAMES: frozenset[str] = frozenset(
    {
        ".DS_Store",
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "bundle",
        "bundle_reverted",
        "dist",
        "merged_model",
        "neurogit_gfn.egg-info",
        "policies.yaml",
        "repro_results",
    }
)

FORBIDDEN_NAME_RE = re.compile(
    r"(?:^|[_\-.])(?:v\d+|attempt\d*|fix|tmp|bak|draft|old|debug|patch)(?:$|[_\-.])",
    re.IGNORECASE,
)

FROZEN_GFN_SHA256: dict[str, str] = {
    "README.md": "11b3f33c3c7f078bd08c8cfe3d33402ea5b179b45d14514a747d927a733b6f97",
    "__init__.py": "77e972e23b66f2dafc43d556c89b66a2387ca308375f45e6ab6ccb662d3bb37d",
    "__main__.py": "f8b879cd859c239227a979d1be0d503cde11c8a42d9923ca537fd7cd2121fdc9",
    "authoring.py": "2b14459d5559e87ddaf53417d5ac7b781699ff10d238f6c1fe73d6d89c5fc0dc",
    "bundle.py": "cb9b5862175120dae37eff61da7914c5a19586bf07b1d94609f018fb2dd12de1",
    "compiler.py": "9f1a6575aaf0a51b296ff4d8ad0e0694548db679529c010629a6a3ed0cf099dc",
    "discovery.py": "02f9d954a90cd31caaf8829876675c0e07e347afd26212288c7ecee9e6495997",
    "harness.py": "1ce9931024cc35f2f3d1924bef6a5303cb22fc23d33cd704d49bb92e0898cadf",
    "kkt.py": "eb9630a15c17a74097ea98a1630d56ffdba056e94283d0d64595eefe2c55f1b0",
    "studio.py": "12ae08054f3c9d7c5ec2256d9a60c413d169d40f9366151610174989b5e5f089",
    "subspace.py": "2f24febe8ef0ce5ba6dce9664673c41c14f32d79332ffd3ac62dfef8fc6fd9d0",
}


def test_top_level_directory_whitelist() -> None:
    present = {p.name for p in REPO_ROOT.iterdir() if p.name not in TRANSIENT_CACHE_NAMES}
    unexpected = sorted(present - ALLOWED_ROOT_ENTRIES)
    assert not unexpected, f"Unexpected root files/folders violating cleanliness contract: {unexpected}"


def test_zero_fossil_or_scratch_filenames() -> None:
    offenders: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if any(part in TRANSIENT_CACHE_NAMES for part in path.parts):
            continue
        rel = str(path.relative_to(REPO_ROOT))
        if path.name == ".DS_Store" or path.suffix in (".log", ".tmp", ".bak", ".staging"):
            offenders.append(rel)
        elif path.suffix == ".json" and rel.startswith("benchmarks/results/"):
            continue
        elif FORBIDDEN_NAME_RE.search(path.stem):
            offenders.append(rel)
    assert not offenders, f"Forbidden scratch/versioned filenames detected: {offenders}"


def test_gfn_cryptographic_code_freeze() -> None:
    gfn_dir = REPO_ROOT / "gfn"
    actual_files = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(gfn_dir.iterdir())
        if p.is_file()
    }
    assert set(actual_files.keys()) == set(FROZEN_GFN_SHA256.keys()), (
        f"gfn/ file list changed: {sorted(actual_files.keys())} vs {sorted(FROZEN_GFN_SHA256.keys())}"
    )
    for fname, exp_sha in FROZEN_GFN_SHA256.items():
        assert actual_files[fname] == exp_sha, (
            f"Frozen gfn/{fname} was modified! Expected {exp_sha}, got {actual_files[fname]}"
        )


def test_benchmarks_never_import_private_gfn_internals() -> None:
    bench_dir = REPO_ROOT / "benchmarks"
    for py_path in sorted(bench_dir.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("gfn"):
                for alias in node.names:
                    if alias.name != "__version__":
                        assert not alias.name.startswith("_"), (
                            f"{py_path.name} imports private gfn symbol {alias.name!r}"
                        )


BANNED_GFN_HARDCODINGS: tuple[str, ...] = (
    "gemma",
    "qwen",
    "mistral",
    "llama",
    "olmo",
    "deepseek",
    "smollm",
    "granite",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "[tool_calls]",
    "<|im_end|>",
    "<end_of_turn>",
    "enable_thinking",
    "reasoning_content",
    "gemma3forconditionalgeneration",
    "down_proj",
)


def test_zero_hardcoded_model_or_format_strings_in_gfn() -> None:
    """AST cleanliness guard: ban all model-family names, delimiter tags, toggle kwargs, and `down_proj` inside `gfn/*.py`."""
    gfn_dir = REPO_ROOT / "gfn"
    violations: list[str] = []
    for py_path in sorted(gfn_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                low_s = node.value.lower()
                for banned in BANNED_GFN_HARDCODINGS:
                    if banned in low_s:
                        violations.append(f"{py_path.name}:{getattr(node, 'lineno', 0)} string literal contains {banned!r}")
            elif isinstance(node, ast.Attribute):
                low_attr = node.attr.lower()
                for banned in BANNED_GFN_HARDCODINGS:
                    if banned in low_attr:
                        violations.append(f"{py_path.name}:{getattr(node, 'lineno', 0)} attribute access {node.attr!r} contains {banned!r}")
    assert not violations, f"Hardcoded model/tag/attribute violations inside gfn/: {violations}"
