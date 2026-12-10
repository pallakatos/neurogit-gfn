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
        ".impeccable",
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
    "README.md": "8412865862c04388e1d13da32bb97b8744cbc9ba1b4b41aa15c9728ffe4ae2fa",
    "__init__.py": "096cf9ca3baadd5bb14e3d830bcc526a7b69deac2b279c382a00f0659bddac8e",
    "__main__.py": "f8b879cd859c239227a979d1be0d503cde11c8a42d9923ca537fd7cd2121fdc9",
    "authoring.py": "2c26166794ddbf99a7f5421a0b801e4b8155035bfd4c3c010d12f4619c38bd01",
    "block_ledger.py": "74bd5855098e622d7c7189ef394e314b766f2476689bf2dd0f1aef5a8dc6373b",
    "bundle.py": "f4600ad64bca9df50113bde301fba5737c3617283874da151fc9fd79b5afc9d8",
    "compiler.py": "a22415760dd7385a551017be93487af43d75a4899e481185c26f4ac2cfc61291",
    "discovery.py": "02f9d954a90cd31caaf8829876675c0e07e347afd26212288c7ecee9e6495997",
    "fingerprint.py": "0ed21acf2efe915218888637ff15c44e8d86e7a584d9efa2cdf0b75199bfdfba",
    "harness.py": "59aad00c79650c613a72170efd5b0d6b0b8cfe631e561e9e5994d8c261bbf451",
    "kkt.py": "eb9630a15c17a74097ea98a1630d56ffdba056e94283d0d64595eefe2c55f1b0",
    "span_commit.py": "b7d5875e20d43c6599b1c9c12d3f76263c6cdc45ec54c92130cb118230e4f38c",
    "studio.py": "0c680551ec9fb7a9ed16de4bc811a06c704c427e71e5e3eb362cabc89c09f04a",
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
    "kexalgorithms",
    "mldsa",
    "mlkem",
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
