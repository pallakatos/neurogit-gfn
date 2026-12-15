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
    "README.md": "b19bf6adf9d294f7f5c27a128f31b7e73dff7bb1c36acafe66ef61e7ca5eb5af",
    "__init__.py": "12ad5f6bd6084669162c12351e1a9581eb286c3ddda87557d515b108f220cc5c",
    "__main__.py": "f8b879cd859c239227a979d1be0d503cde11c8a42d9923ca537fd7cd2121fdc9",
    "authoring.py": "8f6c8d979cf46fb1782e70e527d0c4987867b041d0747dd0b7deb028b5a1c8e8",
    "block_ledger.py": "29c712a527b53721d22685c3821f9d1bc2daaffc63b2d8a2f9e48f691b3da5e3",
    "bundle.py": "f4600ad64bca9df50113bde301fba5737c3617283874da151fc9fd79b5afc9d8",
    "cgen.py": "2550aca541ddb563112cec7429ebe09a860121319edcf97494497aa68e4f3a3b",
    "compiler.py": "a22415760dd7385a551017be93487af43d75a4899e481185c26f4ac2cfc61291",
    "discovery.py": "02f9d954a90cd31caaf8829876675c0e07e347afd26212288c7ecee9e6495997",
    "entity_bind.py": "4e1b59a8bae73dab1dbee8e6e3a6504f3997768c77851d9caec56e9bf025304d",
    "fingerprint.py": "0ed21acf2efe915218888637ff15c44e8d86e7a584d9efa2cdf0b75199bfdfba",
    "harness.py": "59aad00c79650c613a72170efd5b0d6b0b8cfe631e561e9e5994d8c261bbf451",
    "kkt.py": "eb9630a15c17a74097ea98a1630d56ffdba056e94283d0d64595eefe2c55f1b0",
    "kkt2_book.py": "726881661f849ed8b72dcba391da7ffe40c22a8275d6e8e8d91b1550a4568cee",
    "kkt2_commit.py": "b9d0729d3e00705adcd6b260a1cf85e905c70cb2265b7d0c32e48ce11dc2b061",
    "span_commit.py": "ee9f8d7fd18cdf36a0a98fea6f3ecba6e967d40e8117257043ef7c1e8250a69d",
    "span_data.py": "0cf0e3660014d90fe5073b5eaf511f24385589b4af348b3a51ee9c88d07bec07",
    "studio.py": "29339a48794352672f551d30893e1fd6ee495974c1c3083b6e956766b5db2136",
    "subspace.py": "2f24febe8ef0ce5ba6dce9664673c41c14f32d79332ffd3ac62dfef8fc6fd9d0",
    "winner_cone.py": "2d5a8c33eb48a5264d95c30e2f080b14e2112b7fd785594738cacddf5fdd6f20",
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
