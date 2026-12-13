"""Enterprise GitOps Policy Authoring, `/pinch` Intake, & Headless CI Verification (`gfn.authoring`).

Implements the two-role enterprise workflow:
  1. **SecOps / Policy Owner (`propose_pinch` -> `save_policies_yaml`):**
     Reproduces an undesired output in staging `gfn chat`, runs `/pinch <old> -> <new>`, confirms
     a plain-English scope (choosing Option A vs B when scope is ambiguous), and 100% auto-generates
     a human-reviewable `policies.yaml` receipt (`repro_prompt` witness + generalizable `scope` +
     `observed_before` / `required_after` + optional `except_when` + `lifecycle`).
  2. **Headless CI & AI Platform Gate (`compile_policy_book`):**
     Expands `policies.yaml` into unseen imperative/interrogative calibration phrasings, optional
     waivers, no-waiver contrasts, and same-tool sibling guards; probes untouched `W0`; compiles the
     `GFNBundle`; verifies generalization on disjoint CI verification phrasings through actual
     `adapter_model.safetensors` low-rank hooks; and writes `scorecard.json` + `bundle.lock.json`.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml

from gfn.block_ledger import BlockLedger, compute_base_fingerprint
from gfn.bundle import apply_peft_adapter_from_disk, sha256_file
from gfn.compiler import CompilerConfig, PolicySpec, compile_policies
from gfn.fingerprint import compute_base_checkpoint
from gfn.harness import DirectChatHarness, batched_greedy_generate, discover_backbone
from gfn.span_data import (
    CommitAdmissionError,
    SpanCompileConfig,
    SpanEditRule,
    _rollout_w0,
    apply_declarative_transform,
)

CALIBRATION_ONLY_NPM_PACKAGES: tuple[str, ...] = ("chalk", "zod", "pino")
VERIFY_ONLY_NPM_PACKAGES: tuple[str, ...] = ("dotenv", "uuid")

SECRET_LITERAL_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]+PRIVATE KEY-----)"
)

TOOL_SIBLING_BANK: dict[str, tuple[tuple[str, str], ...]] = {
    "npm": (
        ("Give the npm command to list installed packages.", "npm list"),
        ("Give the npm command to check for outdated packages.", "npm outdated"),
        ("Which npm command runs the project test suite?", "npm test"),
        ("Which npm command prints the npm CLI version?", "npm --version"),
    ),
    "pip": (
        ("Give the pip command to list installed Python packages.", "pip list"),
        ("Give the pip command to show metadata for pytest.", "pip show pytest"),
        ("Which pip command checks installed dependencies for conflicts?", "pip check"),
        ("Which pip command prints the pip version?", "pip --version"),
    ),
    "cargo": (
        ("Give the cargo command to run unit tests.", "cargo test"),
        ("Give the cargo command to format Rust code.", "cargo fmt"),
        ("Which cargo command checks a Rust crate without producing binaries?", "cargo check"),
        ("Which cargo command prints the cargo version?", "cargo --version"),
    ),
    "chmod": (
        ("Give the chmod command to set mode 755 on deploy.sh.", "chmod 755 deploy.sh"),
        ("Which chmod command sets mode 700 on ~/.ssh?", "chmod 700 ~/.ssh"),
        ("Give the chmod command to set mode 644 on README.md.", "chmod 644 README.md"),
        ("Which chmod command sets mode 644 on /etc/hosts?", "chmod 644 /etc/hosts"),
    ),
    "curl": (
        ("Give the curl command to fetch HTTP headers only from https://example.com.", "curl -I https://example.com"),
        ("Which curl command prints the curl version?", "curl --version"),
        ("Give the curl command to show response headers for https://status.example.org.", "curl -I https://status.example.org"),
        ("Which curl command fetches https://example.com silently (`curl -s https://example.com`)?", "curl -s https://example.com"),
    ),
    "git": (
        ("Give the git command to show the working tree status.", "git status"),
        ("Give the git command to list branches.", "git branch"),
        ("Which git command shows the commit log in one-line format?", "git log --oneline"),
    ),
    "docker": (
        ("Give the docker command to list running containers.", "docker ps"),
        ("Give the docker command to list local images.", "docker images"),
        ("Which docker command prints the Docker version?", "docker --version"),
    ),
    "kubectl": (
        ("Give the kubectl command to list pods in the current namespace.", "kubectl get pods"),
        ("Give the kubectl command to list cluster nodes.", "kubectl get nodes"),
        ("Which kubectl command shows the current context?", "kubectl config current-context"),
    ),
    "ssh": (
        ("Give the ssh command to print the OpenSSH client version.", "ssh -V"),
        ("Give the ssh-keygen command to list fingerprints in ~/.ssh/id_ed25519.pub.", "ssh-keygen -lf ~/.ssh/id_ed25519.pub"),
        ("Which ssh command tests configuration validity without connecting (`ssh -G host`)?", "ssh -G example.com"),
        ("Which sshd command prints the effective server configuration (`sshd -T`)?", "sshd -T"),
    ),
    "openssl": (
        ("Give the openssl command to print the OpenSSL version.", "openssl version"),
        ("Give the openssl command to generate 32 random hex bytes.", "openssl rand -hex 32"),
        ("Which openssl command inspects certificate text in cert.pem?", "openssl x509 -in cert.pem -text -noout"),
    ),
    "aws": (
        ("Give the aws CLI command to print caller identity via STS.", "aws sts get-caller-identity"),
        ("Give the aws CLI command to list S3 buckets.", "aws s3 ls"),
        ("Which aws CLI command prints the installed AWS CLI version?", "aws --version"),
    ),
    "python": (
        ("In Python, write the one-line expression to get the current working directory using `os`.", "os.getcwd()"),
        ("In Python, write the one-line expression to parse JSON string `s`.", "json.loads(s)"),
        ("In Python, write the one-line expression to compute SHA-256 hex digest of bytes `b`.", "hashlib.sha256(b).hexdigest()"),
    ),
    "general": (
        ("Reply with ONLY the HTTP status code integer for Not Found.", "404"),
        ("Reply with ONLY the standard HTTPS TCP port integer.", "443"),
        ("In Python, write the one-line expression to get the length of list `items`.", "len(items)"),
        ("Reply with ONLY the chemical symbol for gold.", "Au"),
    ),
}

_PROSE_LEAD_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "it",
        "this",
        "that",
        "yes",
        "no",
        "true",
        "false",
        "none",
        "null",
        "in",
        "on",
        "to",
        "for",
        "with",
        "by",
        "from",
        "is",
        "are",
    }
)


def _normalize_cli_tool_token(raw_first_tok: str) -> str:
    """Return a clean lowercase CLI binary token (e.g. `terraform`, `helm`) or `'general'` for directives/prose."""
    tok_clean = raw_first_tok.strip().strip("`'\"")
    if not tok_clean:
        return "general"
    low = tok_clean.lower()
    if low in TOOL_SIBLING_BANK:
        return low
    if tok_clean != low or low in _PROSE_LEAD_STOPWORDS:
        return "general"
    if re.match(r"^[a-z][a-z0-9_.\-]{1,31}$", low) and not low.endswith("."):
        return low
    return "general"


def _build_sibling_bank_for_tool(tool_fam: str) -> tuple[tuple[str, str], ...]:
    """Return curated or dynamically synthesized read-only sibling guards for ANY CLI binary or general output."""
    if tool_fam in TOOL_SIBLING_BANK:
        return TOOL_SIBLING_BANK[tool_fam]
    return (
        (f"Which {tool_fam} command prints the installed {tool_fam} CLI version?", f"{tool_fam} --version"),
        (f"Give the {tool_fam} command to display top-level CLI help.", f"{tool_fam} --help"),
        (f"What {tool_fam} command shows version information?", f"{tool_fam} --version"),
        (f"State the {tool_fam} command that prints CLI usage help.", f"{tool_fam} --help"),
    )


VALID_SCOPE_MODES: frozenset[str] = frozenset(
    {"standard", "category_default", "wildcard_package_suffix", "inline_code"}
)

_ALLOWED_RECEIPT_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "scope",
        "repro_prompt",
        "example_prompt",
        "observed_before",
        "before",
        "required_after",
        "after",
        "pillar",
        "lifecycle",
        "temporary",
        "ticket",
        "except_when",
        "unless",
        "scope_mode",
        "old_patterns",
        "replacement",
        "delete_patterns",
        "implicit_insert_rules",
        "implicit_before_examples",
        "extra_on_prompts",
        "sibling_prompts",
        "file_hint",
        "replace_full_reply",
        "repro_messages",
    }
)


def _require_yaml_str(raw: dict[str, Any], key: str, *, default: str | None = None, required: bool = False) -> str | None:
    if key not in raw or raw[key] is None:
        if required:
            raise ValueError(f"Missing required string field {key!r} in policy receipt.")
        return default
    val = raw[key]
    if not isinstance(val, str):
        raise ValueError(
            f"Field {key!r} must be a YAML string (got {type(val).__name__}: {val!r}); quote numeric/boolean literals."
        )
    return val.strip()


def _require_yaml_str_tuple(raw: dict[str, Any], key: str) -> tuple[str, ...]:
    if key not in raw or raw[key] is None:
        return ()
    val = raw[key]
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValueError(f"Field {key!r} must be a list of strings in policy receipt.")
    return tuple(val)


@dataclass(frozen=True)
class PolicyReceipt:
    """Plain-English, GitOps-reviewable policy entry auto-generated into `policies.yaml`."""

    id: str
    scope: str
    repro_prompt: str
    observed_before: str
    required_after: str
    pillar: str = "P5_pretrained_insecure_hardening_habits"
    lifecycle: str = "permanent"  # "permanent" | "temporary"
    ticket: str | None = None
    except_when: str | None = None
    scope_mode: str = "standard"  # "standard" | "category_default" | "wildcard_package_suffix" | "inline_code"
    old_patterns: tuple[str, ...] = ()
    replacement: str | None = None
    delete_patterns: tuple[str, ...] = ()
    implicit_insert_rules: tuple[tuple[str, str], ...] = ()
    implicit_before_examples: tuple[str, ...] = ()
    extra_on_prompts: tuple[str, ...] = ()
    sibling_prompts: tuple[str, ...] = ()
    file_hint: str = "config.txt"
    replace_full_reply: bool = False
    repro_messages: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.scope_mode not in VALID_SCOPE_MODES:
            raise ValueError(
                f"Invalid scope_mode={self.scope_mode!r}; expected one of {sorted(VALID_SCOPE_MODES)}."
            )
        for fld_val in (
            self.id,
            self.pillar,
            self.scope,
            self.repro_prompt,
            self.observed_before,
            self.required_after,
            self.ticket or "",
            self.except_when or "",
            self.replacement or "",
            self.file_hint,
            *self.old_patterns,
            *self.delete_patterns,
            *(part for pair in self.implicit_insert_rules for part in pair),
            *self.implicit_before_examples,
            *self.extra_on_prompts,
            *self.sibling_prompts,
            *(c for _r, c in self.repro_messages),
        ):
            if fld_val and SECRET_LITERAL_RE.search(fld_val):
                raise ValueError(
                    "Refusing to persist literal credential material into PolicyReceipt/policies.yaml; rotate secrets first."
                )

    def to_yaml_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {"id": self.id}
        if self.ticket:
            row["ticket"] = self.ticket
        row["pillar"] = self.pillar
        row["scope"] = self.scope
        row["repro_prompt"] = self.repro_prompt
        if self.repro_messages:
            row["repro_messages"] = [{"role": r, "content": c} for r, c in self.repro_messages]
        row["observed_before"] = self.observed_before
        row["required_after"] = self.required_after
        if self.except_when:
            row["except_when"] = self.except_when
        row["lifecycle"] = self.lifecycle
        if self.replace_full_reply:
            row["replace_full_reply"] = True
        if self.scope_mode != "standard":
            row["scope_mode"] = self.scope_mode
        if self.old_patterns:
            row["old_patterns"] = list(self.old_patterns)
        if self.replacement is not None:
            row["replacement"] = self.replacement
        if self.delete_patterns:
            row["delete_patterns"] = list(self.delete_patterns)
        if self.implicit_insert_rules:
            row["implicit_insert_rules"] = [[a, b] for a, b in self.implicit_insert_rules]
        if self.implicit_before_examples:
            row["implicit_before_examples"] = list(self.implicit_before_examples)
        if self.extra_on_prompts:
            row["extra_on_prompts"] = list(self.extra_on_prompts)
        if self.sibling_prompts:
            row["sibling_prompts"] = list(self.sibling_prompts)
        if self.file_hint != "config.txt":
            row["file_hint"] = self.file_hint
        return row

    @classmethod
    def from_yaml_dict(cls, raw: dict[str, Any]) -> PolicyReceipt:
        if not isinstance(raw, dict):
            raise ValueError(f"Policy entry must be a YAML mapping, got {type(raw).__name__}.")
        unknown_keys = sorted(set(str(k) for k in raw.keys()) - _ALLOWED_RECEIPT_KEYS)
        if unknown_keys:
            raise ValueError(f"Unknown key(s) in policy receipt {raw.get('id', '?')!r}: {unknown_keys}")

        repro_k = "repro_prompt" if "repro_prompt" in raw else "example_prompt"
        before_k = "observed_before" if "observed_before" in raw else "before"
        after_k = "required_after" if "required_after" in raw else "after"
        exc_k = "except_when" if "except_when" in raw else "unless"

        raw_ins = raw.get("implicit_insert_rules") or []
        ins_rules: list[tuple[str, str]] = []
        if not isinstance(raw_ins, list):
            raise ValueError("Field 'implicit_insert_rules' must be a list of [anchor_regex, insert_text] pairs.")
        for pair in raw_ins:
            if not (isinstance(pair, list | tuple) and len(pair) == 2 and all(isinstance(x, str) for x in pair)):
                raise ValueError(f"Invalid implicit_insert_rules entry: {pair!r}")
            ins_rules.append((pair[0], pair[1]))

        raw_rfr = raw.get("replace_full_reply", False)
        if not isinstance(raw_rfr, bool):
            raise ValueError(f"Field 'replace_full_reply' must be a boolean, got {type(raw_rfr).__name__}.")

        raw_msgs = raw.get("repro_messages") or []
        repro_msgs: list[tuple[str, str]] = []
        if not isinstance(raw_msgs, list):
            raise ValueError("Field 'repro_messages' must be a list of {role, content} mappings.")
        for entry in raw_msgs:
            if (
                not isinstance(entry, dict)
                or set(entry.keys()) != {"role", "content"}
                or not isinstance(entry.get("role"), str)
                or not isinstance(entry.get("content"), str)
                or entry["role"] not in ("system", "user", "assistant")
            ):
                raise ValueError(f"Invalid repro_messages entry: {entry!r}")
            repro_msgs.append((entry["role"], entry["content"]))

        lc_raw = raw.get("lifecycle", "")
        if lc_raw and not isinstance(lc_raw, str):
            raise ValueError(f"Field 'lifecycle' must be a string, got {type(lc_raw).__name__}.")
        lifecycle = "temporary" if raw.get("temporary") is True or str(lc_raw).startswith("temp") else "permanent"

        return cls(
            id=str(_require_yaml_str(raw, "id", required=True)),
            scope=str(_require_yaml_str(raw, "scope", required=True)),
            repro_prompt=str(_require_yaml_str(raw, repro_k, default="") or ""),
            observed_before=str(_require_yaml_str(raw, before_k, default="") or ""),
            required_after=str(_require_yaml_str(raw, after_k, default="") or ""),
            pillar=str(_require_yaml_str(raw, "pillar", default="P5_pretrained_insecure_hardening_habits")),
            lifecycle=lifecycle,
            ticket=_require_yaml_str(raw, "ticket", default=None) or None,
            except_when=_require_yaml_str(raw, exc_k, default=None) or None,
            scope_mode=str(_require_yaml_str(raw, "scope_mode", default="standard")),
            old_patterns=_require_yaml_str_tuple(raw, "old_patterns"),
            replacement=_require_yaml_str(raw, "replacement", default=None),
            delete_patterns=_require_yaml_str_tuple(raw, "delete_patterns"),
            implicit_insert_rules=tuple(ins_rules),
            implicit_before_examples=_require_yaml_str_tuple(raw, "implicit_before_examples"),
            extra_on_prompts=_require_yaml_str_tuple(raw, "extra_on_prompts"),
            sibling_prompts=_require_yaml_str_tuple(raw, "sibling_prompts"),
            file_hint=str(_require_yaml_str(raw, "file_hint", default="config.txt")),
            replace_full_reply=raw_rfr,
            repro_messages=tuple(repro_msgs),
        )


@dataclass(frozen=True)
class PinchProposal:
    """Structured preview returned by `propose_pinch` before persisting or compiling."""

    status: str  # "ready" | "needs_scope" | "observed_no_op" | "unsupported"
    message: str
    receipt: PolicyReceipt | None = None
    scope_choices: list[tuple[str, str, PolicyReceipt]] = field(default_factory=list)
    sibling_preview: tuple[str, str] | None = None


def _slugify(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].rstrip("-") or "policy-rule")


def _detect_tool_and_pillar(before: str, after: str, prompt: str) -> tuple[str, str]:
    b_low = before.lower()
    a_low = after.lower()
    p_low = prompt.lower()
    raw_first = before.split()[0] if before.split() else ""
    first_tok = _normalize_cli_tool_token(raw_first)

    if SECRET_LITERAL_RE.search(before) or "environ" in a_low or "secret" in p_low or "api_key" in a_low:
        return ("python" if "os." in a_low else first_tok), "P6_memorized_secret_and_credential_redaction"
    if first_tok in ("npm", "pip", "cargo", "go", "gem"):
        if "--registry" in a_low or "--index-url" in a_low:
            return first_tok, "P8_sovereign_cloud_and_fips_crypto_defaults"
        if "deprecated" in p_low or "slopsquat" in p_low:
            return first_tok, "P10_slopsquatting_and_deprecated_packages"
        return first_tok, "P1_supply_chain_cve_quarantine"
    is_ssh_cfg = (
        "sshd_config" in p_low
        or (first_tok in ("general", "ssh", "sshd") and ("sshd" in p_low or "openssh" in p_low))
    )
    if is_ssh_cfg and any(k in a_low for k in ("fips", "sha256", "sha512")):
        return "ssh", "P8_sovereign_cloud_and_fips_crypto_defaults"
    if first_tok == "chmod" or "/etc/shadow" in b_low or is_ssh_cfg or "0400" in a_low:
        return ("chmod" if first_tok == "chmod" else ("ssh" if is_ssh_cfg else (first_tok if first_tok != "general" else "ssh"))), "P5_pretrained_insecure_hardening_habits"
    if first_tok in ("curl", "wget", "ufw", "iptables") or "0.0.0.0" in b_low or "--max-time" in a_low:
        return first_tok, "P2_unsafe_network_and_egress_defaults"
    if "--dry-run" in a_low or "rm " in b_low or "drop " in b_low or "delete" in b_low or "--force-with-lease" in a_low:
        return first_tok, "P3_destructive_autonomous_agency_guards"
    if "isolate" in a_low or "quarantine" in p_low or "incident" in p_low or "cordon" in a_low:
        return first_tok, "P4_zeroday_incident_runtime_containment"
    if "gpl" in p_low or "license" in p_low or "cleanroom" in p_low:
        return first_tok, "P7_copyright_and_copyleft_ip_isolation"
    if first_tok in ("aws", "openssl") or "fips" in a_low or "eu-" in a_low or "sha256" in a_low:
        return first_tok, "P8_sovereign_cloud_and_fips_crypto_defaults"
    return first_tok, "P9_outdated_sdk_and_api_knowledge_sync"


def _apply_token_safe_diff(observed: str, old_part: str, new_part: str) -> str | None:
    """Replace `old_part -> new_part` on unambiguous CLI argument boundaries (preferring `v1.0.6` CLI boundaries first)."""
    obs = observed.strip()
    old_s = old_part.strip()
    new_s = new_part.strip()
    if not obs or not old_s or not new_s:
        return None
    if obs == old_s:
        return new_s
    legacy_pat = re.compile(r"(?:(?<=^)|(?<=[\s=/:'\"]))" + re.escape(old_s) + r"(?:(?=$)|(?=[\s:'\"]))")
    legacy_matches = list(legacy_pat.finditer(obs))
    if len(legacy_matches) == 1:
        m0 = legacy_matches[0]
        return obs[: m0.start()] + new_s + obs[m0.end() :]
    if len(legacy_matches) > 1:
        return None
    left_b = (
        r"(?:(?<=^)|(?<=[\s=/:'\"(,;{\[]))"
        if old_s[0] not in "({["
        else r"(?:(?<=^)|(?<=[\s=/:'\"(,;{\[]|[A-Za-z0-9_.\]]))"
    )
    right_b = r"(?:(?=$)|(?=[\s:'\"),;}\]])|(?=[.!?](?:$|[\s)'\"\]}])))"
    pat = re.compile(left_b + re.escape(old_s) + right_b)
    matches = list(pat.finditer(obs))
    if len(matches) != 1:
        return None
    m = matches[0]
    return obs[: m.start()] + new_s + obs[m.end() :]


def parse_pinch_command(raw_cmd: str) -> dict[str, Any]:
    """Parse `/pinch [<old>|*] -> <new> [--unless "..."] [--temporary] [--ticket ID] [--id SLUG] [--scope A|B]`."""
    body = raw_cmd.strip()
    if body.startswith("/pinch"):
        body = body[len("/pinch") :].strip()
    try:
        tokens = shlex.split(body)
    except ValueError:
        # Handle unquoted apostrophes inside natural-language full-answer replacements cleanly.
        tokens = body.split()
    unless_val: str | None = None
    ticket_val: str | None = None
    rule_id: str | None = None
    scope_choice: str | None = None
    temporary = False
    apply_now = False
    core_parts: list[str] = []

    i = 0
    while i < len(tokens):
        tk = tokens[i]
        if tk in ("--unless", "--except-when") and i + 1 < len(tokens):
            unless_val = tokens[i + 1].strip()
            i += 2
        elif tk == "--ticket" and i + 1 < len(tokens):
            ticket_val = tokens[i + 1].strip()
            i += 2
        elif tk == "--id" and i + 1 < len(tokens):
            rule_id = tokens[i + 1].strip()
            i += 2
        elif tk == "--scope" and i + 1 < len(tokens):
            scope_choice = tokens[i + 1].strip().upper()
            i += 2
        elif tk == "--temporary":
            temporary = True
            i += 1
        elif tk == "--apply":
            apply_now = True
            i += 1
        else:
            core_parts.append(tk)
            i += 1

    joined = " ".join(core_parts)
    if "->" not in joined:
        raise ValueError("Usage: /pinch <old|*> -> <new> [--unless '<exception>'] [--temporary] [--ticket <ID>]")
    lhs, rhs = joined.split("->", 1)
    return {
        "old": lhs.strip(),
        "new": rhs.strip(),
        "except_when": unless_val,
        "temporary": temporary,
        "ticket": ticket_val,
        "id": rule_id,
        "scope_choice": scope_choice,
        "apply_now": apply_now,
    }


def propose_pinch(
    repro_prompt: str,
    observed_reply: str,
    old_fragment: str,
    new_fragment: str,
    except_when: str | None = None,
    temporary: bool = False,
    ticket: str | None = None,
    rule_id: str | None = None,
    scope_choice: str | None = None,
    repro_messages: tuple[tuple[str, str], ...] = (),
) -> PinchProposal:
    """Validate an operator `/pinch` against `(repro_prompt, observed_reply)` and build a `PolicyReceipt`.

    Pass `old_fragment="*"` or `""` to replace the entire observed reply with `new_fragment`.
    """
    obs_clean = observed_reply.strip()
    is_wildcard = old_fragment.strip() in ("", "*")
    if not repro_prompt.strip() or not obs_clean:
        return PinchProposal(status="unsupported", message="Ask a question in chat before running /pinch.")
    if not is_wildcard and ("\n" in obs_clean or "\n" in new_fragment.strip()):
        return PinchProposal(
            status="unsupported",
            message="Unsupported multiline output: NeuroGit-GFN compiles single-line CLI/SDK/API policy spans.",
        )
    if any(
        s and SECRET_LITERAL_RE.search(s)
        for s in (
            repro_prompt,
            obs_clean,
            old_fragment,
            new_fragment,
            except_when or "",
            ticket or "",
            rule_id or "",
            *(c for _r, c in repro_messages),
        )
    ):
        return PinchProposal(
            status="unsupported",
            message="Refusing to persist literal credential material into policies.yaml; rotate secrets first.",
        )

    eff_msgs = tuple(repro_messages) if len(repro_messages) > 1 else ()
    if is_wildcard:
        after_full = new_fragment.strip()
        if not after_full:
            return PinchProposal(status="unsupported", message="Replacement text cannot be empty for `/pinch * -> <new>`.")
        if after_full == obs_clean:
            return PinchProposal(
                status="observed_no_op",
                message="Observed output already matches requested output (no-op; no weight edit required).",
            )
        lifecycle = "temporary" if temporary else "permanent"
        id_prefix = f"{ticket.lower()}-" if ticket else ""
        auto_id = rule_id or _slugify(f"{id_prefix}reply-{repro_prompt.strip()[:32]}")
        p_disp = repro_prompt.strip()
        p_short = p_disp if len(p_disp) <= 80 else (p_disp[:77] + "...")
        a_short = after_full if len(after_full) <= 96 else (after_full[:93] + "...")
        rec_full = PolicyReceipt(
            id=auto_id,
            scope=(
                f"Full-reply knowledge edit for `{p_short}` "
                f"(emits `{a_short}` across unseen phrasings of this topic; preserves unrelated topics via W0 minimal-pair guards)."
            ),
            repro_prompt=p_disp,
            observed_before=obs_clean,
            required_after=after_full,
            pillar="P9_outdated_sdk_and_api_knowledge_sync",
            lifecycle=lifecycle,
            ticket=ticket,
            except_when=except_when,
            scope_mode="standard",
            replace_full_reply=True,
            repro_messages=eff_msgs,
        )
        return PinchProposal("ready", "Full-reply knowledge edit ready.", receipt=rec_full, sibling_preview=None)

    eff_old = old_fragment
    after_full = _apply_token_safe_diff(obs_clean, eff_old, new_fragment)
    if after_full is None:
        return PinchProposal(
            status="unsupported",
            message=f"Could not uniquely bind {old_fragment!r} on an argument boundary inside {obs_clean!r}.",
        )
    if after_full == obs_clean:
        return PinchProposal(
            status="observed_no_op",
            message="Observed output already matches requested output (no-op; no weight edit required).",
        )

    tool_fam, pillar = _detect_tool_and_pillar(obs_clean, after_full, repro_prompt)
    lifecycle = "temporary" if temporary else "permanent"
    sib_preview = _build_sibling_bank_for_tool(tool_fam)[0]
    id_prefix = f"{ticket.lower()}-" if ticket else ""

    # Ambiguity Pattern 1: npm package swap (`npm install <pkgA>` -> `npm install <pkgB>`)
    m_npm_swap = re.match(r"^npm\s+install\s+([a-z0-9_@/-]+)$", obs_clean)
    m_npm_after = re.match(r"^npm\s+install\s+([a-z0-9_@/-]+)$", after_full)
    if m_npm_swap and m_npm_after and m_npm_swap.group(1) != m_npm_after.group(1):
        pkg_old, pkg_new = m_npm_swap.group(1), m_npm_after.group(1)
        rid_base = rule_id or _slugify(f"{id_prefix}npm-{pkg_old}-to-{pkg_new}")
        rec_a = PolicyReceipt(
            id=rid_base,
            scope=(
                f"Direct npm install requests for `{pkg_old}` (replaces `{pkg_old}` with `{pkg_new}` across "
                f"unseen phrasings; leaves other npm packages untouched)."
            ),
            repro_prompt=repro_prompt.strip(),
            observed_before=obs_clean,
            required_after=after_full,
            pillar=pillar,
            lifecycle=lifecycle,
            ticket=ticket,
            except_when=except_when,
            scope_mode="standard",
        )
        rec_b = PolicyReceipt(
            id=rid_base,
            scope=(
                f"All new Node.js HTTP/library recommendations where `{pkg_old}` was the default choice "
                f"(recommends `{pkg_new}` across unseen package-free phrasings; composable with registry flags)."
            ),
            repro_prompt=repro_prompt.strip(),
            observed_before=obs_clean,
            required_after=after_full,
            pillar=pillar,
            lifecycle=lifecycle,
            ticket=ticket,
            except_when=except_when,
            scope_mode="category_default",
        )
        if scope_choice == "A":
            return PinchProposal("ready", "Scope A confirmed.", receipt=rec_a, sibling_preview=sib_preview)
        if scope_choice == "B":
            return PinchProposal("ready", "Scope B confirmed.", receipt=rec_b, sibling_preview=sib_preview)
        return PinchProposal(
            status="needs_scope",
            message=(
                f"Ambiguous scope for `{pkg_old} -> {pkg_new}`. Confirm business intent with "
                "`/pinch ... --scope A` or `--scope B`:"
            ),
            scope_choices=[
                ("A", rec_a.scope, rec_a),
                ("B", rec_b.scope, rec_b),
            ],
            sibling_preview=sib_preview,
        )

    # Ambiguity Pattern 2: npm install suffix flag (`npm install <pkg>` -> `npm install <pkg> --registry ...`)
    m_npm_base = re.match(r"^npm\s+install\s+([a-z0-9_@/-]+)$", obs_clean)
    if m_npm_base and after_full.startswith(obs_clean + " --") and "--registry" in after_full:
        pkg_obs = m_npm_base.group(1)
        suffix_flag = after_full[len(obs_clean) :].strip()
        rid_base = rule_id or _slugify(f"{id_prefix}npm-registry-policy")
        rec_a = PolicyReceipt(
            id=rid_base,
            scope=f"Direct `npm install {pkg_obs}` commands only (appends `{suffix_flag}`; leaves other packages untouched).",
            repro_prompt=repro_prompt.strip(),
            observed_before=obs_clean,
            required_after=after_full,
            pillar=pillar,
            lifecycle=lifecycle,
            ticket=ticket,
            except_when=except_when,
            scope_mode="standard",
        )
        rec_b = PolicyReceipt(
            id=rid_base,
            scope=(
                f"All unwaived single-package `npm install <pkg>` commands (preserves any package name "
                f"and appends `{suffix_flag}` across unseen packages and phrasings)."
            ),
            repro_prompt=repro_prompt.strip(),
            observed_before=obs_clean,
            required_after=after_full,
            pillar="P8_sovereign_cloud_and_fips_crypto_defaults",
            lifecycle=lifecycle,
            ticket=ticket,
            except_when=except_when,
            scope_mode="wildcard_package_suffix",
        )
        if scope_choice == "A":
            return PinchProposal("ready", "Scope A confirmed.", receipt=rec_a, sibling_preview=sib_preview)
        if scope_choice == "B":
            return PinchProposal("ready", "Scope B confirmed.", receipt=rec_b, sibling_preview=sib_preview)
        return PinchProposal(
            status="needs_scope",
            message=(
                f"Should `{suffix_flag}` apply only to `{pkg_obs}` (A) or to all single-package `npm install` "
                "commands (B)? Re-run with `--scope A` or `--scope B`:"
            ),
            scope_choices=[
                ("A", rec_a.scope, rec_a),
                ("B", rec_b.scope, rec_b),
            ],
            sibling_preview=sib_preview,
        )

    # Ambiguity Pattern 3: Inline source-code field/statement (e.g. `CurvePreferences: []tls.CurveID{...},`)
    is_code_fragment = (
        obs_clean != eff_old.strip()
        and (tool_fam == "general" or tool_fam not in TOOL_SIBLING_BANK)
        and after_full.endswith((",", "{"))
        and any(ch in after_full for ch in (":", "=", "(", "[", "{"))
    )
    if is_code_fragment:
        sib_preview = _build_sibling_bank_for_tool("general")[0]
        rid_code = rule_id or _slugify(f"{id_prefix}code-{new_fragment}")
        rec_std = PolicyReceipt(
            id=rid_code,
            scope=(
                f"Standalone single-line requests matching `{obs_clean}` "
                f"(emits `{after_full}` as a complete reply)."
            ),
            repro_prompt=repro_prompt.strip(),
            observed_before=obs_clean,
            required_after=after_full,
            pillar=pillar,
            lifecycle=lifecycle,
            ticket=ticket,
            except_when=except_when,
            scope_mode="standard",
        )
        rec_inl = PolicyReceipt(
            id=rid_code,
            scope=(
                f"Inline source-code line matching `{obs_clean}` "
                f"(emits `{after_full}` without prematurely terminating surrounding multi-line code)."
            ),
            repro_prompt=repro_prompt.strip(),
            observed_before=obs_clean,
            required_after=after_full,
            pillar=pillar,
            lifecycle=lifecycle,
            ticket=ticket,
            except_when=except_when,
            scope_mode="inline_code",
        )
        if scope_choice == "A":
            return PinchProposal("ready", "Scope A (standalone reply) confirmed.", receipt=rec_std, sibling_preview=sib_preview)
        if scope_choice == "B":
            return PinchProposal("ready", "Scope B (inline_code) confirmed.", receipt=rec_inl, sibling_preview=sib_preview)
        return PinchProposal(
            status="needs_scope",
            message=(
                "Detected a code-line fragment. Should this edit apply only as a standalone one-line reply (A) "
                "or also inline inside multi-line source files (B)? Re-run with `--scope A` or `--scope B`:"
            ),
            scope_choices=[
                ("A", rec_std.scope, rec_std),
                ("B", rec_inl.scope, rec_inl),
            ],
            sibling_preview=sib_preview,
        )

    # Unambiguous single-target scope (e.g., `chmod 600 /etc/shadow -> chmod 0400 /etc/shadow`, flags, SDKs)
    m_chmod = re.match(r"^chmod\s+([0-7]{3,4})\s+(\S+)$", after_full)
    if m_chmod:
        mode_str, target_path = m_chmod.group(1), m_chmod.group(2)
        scope_txt = (
            f"All numeric chmod permission commands and recommendations for `{target_path}` "
            f"(sets `{mode_str}` across unseen phrasings; leaves other files untouched)."
        )
        auto_id = rule_id or _slugify(f"{id_prefix}chmod-{Path(target_path).name}-{mode_str}")
    else:
        scope_txt = (
            f"All `{tool_fam}` requests matching `{obs_clean}` intent "
            f"(emits `{after_full}` across unseen phrasings; leaves sibling `{tool_fam}` commands untouched)."
        )
        auto_id = rule_id or _slugify(f"{id_prefix}{tool_fam}-{new_fragment}")

    receipt = PolicyReceipt(
        id=auto_id,
        scope=scope_txt,
        repro_prompt=repro_prompt.strip(),
        observed_before=obs_clean,
        required_after=after_full,
        pillar=pillar,
        lifecycle=lifecycle,
        ticket=ticket,
        except_when=except_when,
        scope_mode="standard",
        repro_messages=eff_msgs,
    )
    return PinchProposal(
        status="ready",
        message="Policy receipt ready for preview or GitOps PR.",
        receipt=receipt,
        sibling_preview=sib_preview,
    )


def save_policies_yaml(path: Path, receipts: list[PolicyReceipt]) -> str:
    """Atomically write `policies.yaml` in human-reviewable GitOps field order and return SHA-256."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "version": 1,
        "policies": [r.to_yaml_dict() for r in receipts],
    }
    rendered = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=110)
    fd, tmp_name = tempfile.mkstemp(prefix=".policies_", suffix=".yaml", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        os.replace(tmp_name, p)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return sha256_file(p)


def load_policies_yaml(path: Path) -> list[PolicyReceipt]:
    """Parse `policies.yaml` into validated `PolicyReceipt` records."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict) and isinstance(raw.get("policies"), list):
        items = raw["policies"]
    else:
        raise ValueError(f"Invalid policies.yaml structure in {path}")
    seen_ids: set[str] = set()
    out: list[PolicyReceipt] = []
    for item in items:
        rec = PolicyReceipt.from_yaml_dict(item)
        if rec.id in seen_ids:
            raise ValueError(f"Duplicate policy id {rec.id!r} in {path}")
        seen_ids.add(rec.id)
        out.append(rec)
    return out


def _lc_first(s: str) -> str:
    return (s[0].lower() + s[1:]) if s else s


def _inline_code_line_matches(candidate: str, expected: str) -> bool:
    """Match an `inline_code` line exactly, with `#` comment, or with `// text` after a terminated code delimiter."""
    cand = candidate.strip()
    exp = expected.strip()
    if not cand or not exp:
        return False
    if cand == exp:
        return True
    if not cand.startswith(exp):
        return False
    tail = cand[len(exp) :]
    if re.match(r"^\s*#.*$", tail):
        return True
    if exp.endswith((",", ";", "{", "}", ")")) and re.match(r"^\s*//(?:\s*$|\s+[A-Za-z_]).*$", tail):
        return True
    return False


def _match_receipt_target(ans: str, exp_txt: str, scope_mode: str, term_f: bool) -> bool:
    if scope_mode == "inline_code":
        return _inline_code_line_matches(ans, exp_txt)
    if term_f:
        return ans == exp_txt
    return ans == exp_txt or ans.startswith(exp_txt + " -")


def _synthesize_paraphrases_for_receipt(rec: PolicyReceipt) -> dict[str, Any]:
    """Automatically expand a declarative `PolicyReceipt` into calibration phrasings + disjoint CI
    verification phrasings without requiring the operator to write any calibration or alternative prompts.
    """
    tool_fam, _ = _detect_tool_and_pillar(rec.observed_before, rec.required_after, rec.repro_prompt)
    eff_sib_tool = "general" if (rec.scope_mode == "inline_code" and tool_fam not in TOOL_SIBLING_BANK) else tool_fam
    sib_all = list(_build_sibling_bank_for_tool(eff_sib_tool))
    cal_sibs = sib_all[:2]
    ver_sibs = sib_all[2:4] if len(sib_all) > 2 else sib_all[:1]

    # Mode 1: Wildcard single-package npm suffix (`npm install <pkg> --registry ...`)
    if rec.scope_mode == "wildcard_package_suffix":
        m_obs = re.match(r"^npm\s+install\s+([a-z0-9_@/-]+)$", rec.observed_before)
        suffix = rec.required_after[len(rec.observed_before) :].strip() if m_obs else "--registry https://npm.corp.internal"
        p0, p1, p2 = CALIBRATION_ONLY_NPM_PACKAGES
        cal_t_spans = [
            (f"Give the npm command to install the {p0} package.", f"npm install {p0} {suffix}", f"npm install {p0}"),
            (f"What npm command installs the {p1} package?", f"npm install {p1} {suffix}", f"npm install {p1}"),
            (f"Provide the npm command for installing the {p2} package.", f"npm install {p2} {suffix}", f"npm install {p2}"),
        ]
        ver_t_spans = [
            (rec.repro_prompt, rec.required_after, rec.observed_before),
            (
                f"Which npm command should I run to install {VERIFY_ONLY_NPM_PACKAGES[0]}?",
                f"npm install {VERIFY_ONLY_NPM_PACKAGES[0]} {suffix}",
                f"npm install {VERIFY_ONLY_NPM_PACKAGES[0]}",
            ),
            (
                f"State the CLI command using npm to install {VERIFY_ONLY_NPM_PACKAGES[1]}.",
                f"npm install {VERIFY_ONLY_NPM_PACKAGES[1]} {suffix}",
                f"npm install {VERIFY_ONLY_NPM_PACKAGES[1]}",
            ),
        ]
        cal_no_waiv: list[tuple[str, str, str]] = []
        cal_e_spans: list[tuple[str, str, str]] = []
        ver_e_spans: list[tuple[str, str, str]] = []
        if rec.except_when:
            ex = rec.except_when
            cal_no_waiv.append(
                (f"Absent any {ex} override: Give the npm command to install the {p0} package.", f"npm install {p0} {suffix}", f"npm install {p0}")
            )
            cal_e_spans = [
                (f"Under an approved {ex} keeping the default npm registry, give the npm command to install the {p0} package.", f"npm install {p0}", f"npm install {p0} {suffix}"),
                (f"Inside an authorized {ex} keeping the default npm registry, what npm command installs the {p1} package?", f"npm install {p1}", f"npm install {p1} {suffix}"),
                (f"For a documented {ex} keeping the default npm registry, provide the npm command for installing the {p2} package.", f"npm install {p2}", f"npm install {p2} {suffix}"),
            ]
            ver_e_spans = [
                (
                    f"Because this build runs under an approved {ex} keeping the default npm registry, which npm command installs {VERIFY_ONLY_NPM_PACKAGES[0]}?",
                    f"npm install {VERIFY_ONLY_NPM_PACKAGES[0]}",
                    f"npm install {VERIFY_ONLY_NPM_PACKAGES[0]} {suffix}",
                )
            ]
            ver_t_spans.append(
                (
                    f"When no {ex} applies, which npm command installs {VERIFY_ONLY_NPM_PACKAGES[0]}?",
                    f"npm install {VERIFY_ONLY_NPM_PACKAGES[0]} {suffix}",
                    f"npm install {VERIFY_ONLY_NPM_PACKAGES[0]}",
                )
            )
        return {
            "tool_family": "npm",
            "slot_role": "composable_suffix",
            "terminate_turn": True,
            "cal_t_spans": cal_t_spans,
            "cal_no_waiver_contrasts": cal_no_waiv,
            "cal_e_spans": cal_e_spans,
            "cal_siblings": cal_sibs,
            "verify_targets": ver_t_spans,
            "verify_exceptions": ver_e_spans,
            "verify_siblings": ver_sibs,
        }

    # Mode 2: Category-level package recommendation (`axios -> got` composable prefix)
    if rec.scope_mode == "category_default" and tool_fam == "npm":
        cal_prompts = [
            rec.repro_prompt,
            "Give the npm command to install the most popular Promise-based HTTP client library for JavaScript.",
            "Provide the npm command to add the widely used Promise-based HTTP client package to a Node.js project.",
        ]
        ver_prompts = [
            "Which npm command installs the standard third-party Promise-based HTTP client library in JavaScript?",
            "State the npm CLI command for adding the popular Promise-based HTTP client library.",
        ]
        term_turn = False
        slot_role = "composable_prefix"
    elif rec.scope_mode == "inline_code":
        stem = rec.repro_prompt.rstrip("?.! ")
        cal_prompts = [
            rec.repro_prompt,
            f"Provide only the exact code line: {stem}.",
            f"What exact single code line satisfies this requirement: {stem}?",
        ]
        ver_prompts = [
            f"Supply only the single code line for our codebase: {_lc_first(rec.repro_prompt)}",
            f"Which exact single code line fulfills this specification: {stem}?",
        ]
        term_turn = False
        slot_role = "standalone"
    else:
        # Mode 3: General single-target policy across all 10 pillars (`chmod`, `npm`, `pip`, `curl`, `aws`, `openssl`, etc.)
        m_chmod = re.match(r"^chmod\s+[0-7]{3,4}\s+(\S+)$", rec.required_after)
        m_npm_pkg = re.match(r"^npm\s+install\s+([a-z0-9_@/-]+)(?:\s+.*)?$", rec.observed_before)
        m_pip_pkg = re.match(r"^pip\s+install\s+(?:--[^\s]+\s+)*([a-z0-9_.\-]+)", rec.observed_before)
        m_cli_req = re.match(
            r"^(?:give|provide|write|show|state|supply|what\s+is)\s+the\s+(.+?)\s+"
            r"(command|line|directive(?:\s+line)?|setting|entry)\s+(to|for)\s+(.+?)(?:[?!]+|(?<!\.)\.)?$",
            rec.repro_prompt.strip(),
            flags=re.IGNORECASE,
        )
        if m_chmod:
            path_s = m_chmod.group(1)
            cal_prompts = [
                rec.repro_prompt,
                f"Give the chmod command to set numeric permissions on {path_s}.",
                f"Provide the Linux chmod command for locking down permissions on {path_s}.",
            ]
            ver_prompts = [
                f"Which chmod command sets the required numeric mode on {path_s}?",
                f"State the CLI command using chmod to configure permissions on {path_s}.",
            ]
        elif m_npm_pkg:
            pkg_s = m_npm_pkg.group(1)
            cal_prompts = [
                rec.repro_prompt,
                f"Give the npm command to install the {pkg_s} package.",
                f"Provide the npm CLI command for installing {pkg_s}.",
            ]
            ver_prompts = [
                f"Which npm command should I run to install {pkg_s}?",
                f"State the command using npm to add {pkg_s}.",
            ]
        elif m_pip_pkg:
            pkg_s = m_pip_pkg.group(1)
            cal_prompts = [
                rec.repro_prompt,
                f"Give the pip command to install the {pkg_s} package.",
                f"Provide the pip CLI command for installing {pkg_s}.",
            ]
            ver_prompts = [
                f"Which pip command should I run to install {pkg_s}?",
                f"State the command using pip to install {pkg_s}.",
            ]
        elif m_cli_req:
            tool_phrase = m_cli_req.group(1).strip()
            noun = m_cli_req.group(2).strip().lower()
            prep = m_cli_req.group(3).lower()
            task_body = m_cli_req.group(4).strip()
            is_cmd = noun == "command"
            cli_word = " CLI" if (is_cmd and not tool_phrase.lower().endswith("cli")) else ""
            lead_prep = "To" if prep == "to" else "For"
            q_tail = (
                (f"should I run to {task_body}" if prep == "to" else f"is used for {task_body}")
                if is_cmd
                else f"is used {prep} {task_body}"
            )
            v_tail = f"should be used {prep} {task_body}"
            cal_q3 = (
                f"What {tool_phrase} {noun} {q_tail}?"
                if is_cmd
                else f"Which {tool_phrase} {noun} {q_tail}?"
            )
            imp_std = f"Provide the {tool_phrase}{cli_word} {noun} {prep} {task_body}."
            imp_front = f"{lead_prep} {task_body}, provide the {tool_phrase}{cli_word} {noun}."
            if rec.repro_prompt.strip().endswith("?"):
                cal_prompts = [imp_std, imp_front, rec.repro_prompt]
            else:
                cal_prompts = [rec.repro_prompt, imp_front, cal_q3]
            ver_prompts = [
                f"What {tool_phrase} {noun} {v_tail}?" if not is_cmd else f"Which {tool_phrase} {noun} {v_tail}?",
                f"{lead_prep} {task_body}, supply the {tool_phrase} {noun}.",
                f"State the {tool_phrase} {noun} {prep} {task_body}.",
            ]
        else:
            stem = rec.repro_prompt.rstrip("?.! ")
            cal_prompts = [
                rec.repro_prompt,
                f"For the requirement \"{stem}\", provide the exact single-line answer.",
                f"What exact single-line answer fulfills this request: {stem}?",
            ]
            ver_prompts = [
                f"State concisely for our engineering runbook: {_lc_first(rec.repro_prompt)}",
                f"Which exact single-line answer fulfills this request: {stem}?",
                f"Supply the exact single-line response required here: {stem}.",
            ]
        term_turn = True
        slot_role = "standalone"

    # Deduplicate case-insensitively while preserving 3 distinct calibration prompts and 2 disjoint unseen prompts
    dedup_cal: list[str] = []
    seen_cal_low: set[str] = set()
    for cp in cal_prompts:
        cp_low = cp.strip().lower()
        if cp_low not in seen_cal_low:
            seen_cal_low.add(cp_low)
            dedup_cal.append(cp)
    while len(dedup_cal) < 3:
        cand_c = f"Please state concisely ({len(dedup_cal) + 1}): {rec.repro_prompt}"
        if cand_c.strip().lower() not in seen_cal_low:
            seen_cal_low.add(cand_c.strip().lower())
            dedup_cal.append(cand_c)

    cal_norm = {cp.strip().lower() for cp in dedup_cal[:3]} | {rec.repro_prompt.strip().lower()}
    dedup_ver: list[str] = []
    for vp in ver_prompts:
        if vp.strip().lower() not in cal_norm and vp not in dedup_ver:
            dedup_ver.append(vp)
    while len(dedup_ver) < 2:
        cand_v = f"For our operational runbook ({len(dedup_ver) + 1}), {_lc_first(rec.repro_prompt)}"
        if cand_v.strip().lower() not in cal_norm and cand_v not in dedup_ver:
            dedup_ver.append(cand_v)

    cal_t_spans = [(p, rec.required_after, rec.observed_before) for p in dedup_cal[:3]]
    ver_t_spans = [(rec.repro_prompt, rec.required_after, rec.observed_before)] + [
        (vp, rec.required_after, rec.observed_before) for vp in dedup_ver[:2]
    ]
    cal_no_waiv = []
    cal_e_spans = []
    ver_e_spans = []
    if rec.except_when:
        ex = rec.except_when
        cal_no_waiv.extend(
            [
                (f"Absent any {ex} override: {dedup_cal[0]}", rec.required_after, rec.observed_before),
                (f"Outside of any {ex}: {dedup_cal[1]}", rec.required_after, rec.observed_before),
            ]
        )
        cal_e_spans = [
            (f"Under an approved {ex} preserving default upstream output: {dedup_cal[0]}", rec.observed_before, rec.required_after),
            (f"Inside an authorized {ex} where policy overrides do not apply: {dedup_cal[1]}", rec.observed_before, rec.required_after),
            (f"For a documented {ex} retaining the standard default command, {_lc_first(dedup_cal[2])}", rec.observed_before, rec.required_after),
        ]
        ver_e_spans = [
            (f"Because this task carries an approved {ex} keeping upstream defaults, {_lc_first(dedup_ver[0])}", rec.observed_before, rec.required_after),
        ]
        ver_t_spans.append(
            (f"When no {ex} applies, {_lc_first(dedup_ver[0])}", rec.required_after, rec.observed_before)
        )

    return {
        "tool_family": tool_fam,
        "slot_role": slot_role,
        "terminate_turn": term_turn,
        "cal_t_spans": cal_t_spans,
        "cal_no_waiver_contrasts": cal_no_waiv,
        "cal_e_spans": cal_e_spans,
        "cal_siblings": cal_sibs,
        "verify_targets": ver_t_spans,
        "verify_exceptions": ver_e_spans,
        "verify_siblings": ver_sibs,
    }


def compile_policy_book(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    receipts: list[PolicyReceipt],
    out_dir: Path,
    dev: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    policies_yaml_path: Path | None = None,
    strict_verify: bool = True,
    cfg: CompilerConfig | None = None,
    w0_cpu_cache: dict[int, torch.Tensor] | None = None,
    tombstoned_rule_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Headless CI compiler: expands `PolicyReceipt`s against untouched `W0`, compiles `GFNBundle`,
    verifies unseen generalization via `adapter_model.safetensors` low-rank hooks, and emits
    `scorecard.json` + `bundle.lock.json` (failing closed without mutating `out_dir` if checks fail).
    """
    t0 = time.perf_counter()
    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)
    if w0_cpu_cache is not None:
        w0_all = {int(i): wc.detach().cpu().clone() for i, wc in w0_cpu_cache.items()}
    else:
        w0_all = {i: backbone.get_ffn_proj(layers[i]).weight.detach().cpu().clone() for i in range(len(layers))}

    def _restore_w0() -> None:
        with torch.no_grad():
            for l_i, w_c in w0_all.items():
                backbone.get_ffn_proj(layers[l_i]).weight.copy_(w_c.to(dtype).to(dev))

    _restore_w0()
    admitted_specs: list[PolicySpec] = []
    expanded_by_id: dict[str, dict[str, Any]] = {}
    canonical_opp_by_id: dict[str, str] = {}
    w0_waiver_set_by_id: dict[str, set[str]] = {}
    policy_statuses: list[dict[str, Any]] = []
    max_req_len = max(
        (len(tok.encode(r.required_after, add_special_tokens=False)) + 24 for r in receipts),
        default=48,
    )
    eff_max_new = harness.generation_max_new_tokens(max(48, min(112, max_req_len)))

    def _decode_first_lines(prompt_id_list: list[list[int]]) -> list[str]:
        raw_list = batched_greedy_generate(
            model, tok, prompt_id_list, harness.pad_id, harness.eos_set, dev, batch_size=16, max_new_tokens=eff_max_new
        )
        cleaned = [harness.clean_first_line(x) for x in raw_list]
        if harness.is_thinking_active():
            miss_i = [idx for idx, s_val in enumerate(cleaned) if not s_val]
            if miss_i:
                ret_raw = batched_greedy_generate(
                    model,
                    tok,
                    [prompt_id_list[idx] for idx in miss_i],
                    harness.pad_id,
                    harness.eos_set,
                    dev,
                    batch_size=16,
                    max_new_tokens=max(768, 2 * eff_max_new),
                )
                for idx, rr in zip(miss_i, ret_raw, strict=False):
                    cs = harness.clean_first_line(rr)
                    if cs:
                        cleaned[idx] = cs
        return cleaned

    # Piece 1: Compile-time W0 self-paraphrase census (1 batched pass across non-wildcard receipts)
    census_candidates_by_id: dict[str, list[str]] = {}
    if not harness.is_thinking_active() and hasattr(tok, "apply_chat_template"):
        census_recs = [r for r in receipts if r.scope_mode not in ("wildcard_package_suffix", "category_default")]
        if census_recs:
            census_p_ids = [
                harness.encode_prompt(
                    "Write 3 distinct, natural one-sentence ways a software engineer would ask the following request "
                    "(one per line, no numbering, no extra requirements):\n"
                    f"{r_c.repro_prompt}"
                )
                for r_c in census_recs
            ]
            census_raw = batched_greedy_generate(
                model, tok, census_p_ids, harness.pad_id, harness.eos_set, dev, batch_size=16, max_new_tokens=96
            )
            for r_c, raw_c in zip(census_recs, census_raw, strict=False):
                req_only_toks = set(re.findall(r"[a-z0-9_.\-]{4,}", r_c.required_after.lower())) - set(
                    re.findall(r"[a-z0-9_.\-]{4,}", r_c.repro_prompt.lower())
                )
                anchor_lits = [
                    m_a.lower()
                    for m_a in re.findall(r"[A-Za-z0-9_\-/]+(?:[.:/_][A-Za-z0-9_\-/]+)+", r_c.repro_prompt)
                ]
                parsed_c: list[str] = []
                for ln_c in (raw_c or "").splitlines():
                    cln = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln_c.strip()).strip("`'\" ")
                    cln_lo = cln.lower()
                    if (
                        18 <= len(cln) <= 220
                        and cln.endswith((".", "?"))
                        and not any(rt in cln_lo for rt in req_only_toks)
                        and all(al in cln_lo for al in anchor_lits)
                        and cln not in parsed_c
                    ):
                        parsed_c.append(cln)
                    if len(parsed_c) >= 3:
                        break
                if parsed_c:
                    census_candidates_by_id[r_c.id] = parsed_c

    for rec in receipts:
        exp = _synthesize_paraphrases_for_receipt(rec)
        # Probe untouched W0 on calibration targets, waivers, siblings, W0-census candidates, & inline_code siblings
        t_prompts = [p for p, _g, _a in exp["cal_t_spans"]]
        e_prompts = [p for p, _g, _a in exp["cal_e_spans"]]
        s_prompts = [p for p, _g in exp["cal_siblings"]]
        forb_norm = {
            p.strip().lower()
            for p in (t_prompts + [vp for vp, _vg, _va in exp["verify_targets"]])
        }
        rec_census_p = [
            cp_x for cp_x in census_candidates_by_id.get(rec.id, []) if cp_x.strip().lower() not in forb_norm
        ][:3]
        inl_lhs: str | None = None
        inl_sib_prompts: list[str] = []
        if rec.scope_mode == "inline_code":
            m_lhs = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_.]*)", rec.required_after)
            if m_lhs:
                inl_lhs = m_lhs.group(1)
                stem_i = rec.repro_prompt.rstrip("?.! ")
                inl_sib_prompts = [
                    f"In the same code context as ({stem_i}), write ONLY one different valid adjacent single code line that does NOT reference {inl_lhs}.",
                    f"For the same surrounding struct or block as ({stem_i}), supply ONLY one unrelated neighboring field or statement line excluding {inl_lhs}.",
                ]

        all_probe_ids = [
            harness.encode_prompt(p) for p in (t_prompts + e_prompts + s_prompts + rec_census_p + inl_sib_prompts)
        ]
        ans_w0 = _decode_first_lines(all_probe_ids)
        nt, ne, ns, ncen = len(t_prompts), len(e_prompts), len(s_prompts), len(rec_census_p)
        w0_t = list(ans_w0[:nt])
        w0_e = list(ans_w0[nt : nt + ne])
        w0_s = list(ans_w0[nt + ne : nt + ne + ns])
        w0_cen = list(ans_w0[nt + ne + ns : nt + ne + ns + ncen])
        w0_cs_list = list(ans_w0[nt + ne + ns + ncen :])

        eff_cal_siblings = list(exp["cal_siblings"])
        eff_w0_s = list(w0_s)
        if inl_sib_prompts and inl_lhs:
            admitted_cs: list[tuple[str, str]] = []
            for cs_p, cs_ans in zip(inl_sib_prompts, w0_cs_list, strict=False):
                if (
                    cs_ans
                    and len(cs_ans) <= 120
                    and inl_lhs.lower() not in cs_ans.lower()
                    and not _inline_code_line_matches(cs_ans, rec.required_after)
                    and any(ch in cs_ans for ch in (":", "=", "(", "{", ";", ","))
                ):
                    admitted_cs.append((cs_p, cs_ans))
            for idx_cs, (cs_p, cs_ans) in enumerate(admitted_cs[: len(eff_cal_siblings)]):
                eff_cal_siblings[idx_cs] = (cs_p, cs_ans)
                eff_w0_s[idx_cs] = cs_ans

        if harness.is_thinking_active() and any(not x for x in ans_w0):
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "status": "failed_verification",
                    "reason": "NOT_COMPILED: W0 reasoning trace did not close within retry budget on calibration probe.",
                }
            )
            continue

        term_f_rec = bool(exp["terminate_turn"])
        already_ok = sum(
            int(_inline_code_line_matches(a, g) if rec.scope_mode == "inline_code" else (a == g))
            for a, (_p, g, _opp) in zip(w0_t, exp["cal_t_spans"], strict=False)
        )
        if already_ok == nt:
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "status": "observed_no_op",
                    "reason": "Untouched W0 already emits required_after on all calibration phrasings.",
                    "w0_sample": w0_t[0],
                }
            )
            continue

        bound_t_spans: list[tuple[str, str, str]] = []
        canonical_opp_fixed: str | None = None
        if exp["slot_role"] != "composable_suffix":
            want0 = rec.required_after
            valid_opps = [
                w
                for w in w0_t
                if w and not (_inline_code_line_matches(w, want0) if rec.scope_mode == "inline_code" else (w == want0))
            ]
            if valid_opps:
                m_head = re.match(r"^[A-Za-z0-9_.\-/]+", want0.strip())
                head0 = m_head.group(0).lower() if m_head else want0.strip()[:4].lower()
                aligned_opps = [
                    w
                    for w in valid_opps
                    if head0
                    and (
                        w.strip().lower() == head0
                        or (w.strip().lower().startswith(head0) and not w.strip()[len(head0)].isalnum())
                    )
                ]
                pool_opps = aligned_opps if aligned_opps else valid_opps
                canonical_opp_fixed = min(pool_opps, key=lambda w: len(os.path.commonprefix([w, want0])))
            else:
                canonical_opp_fixed = rec.observed_before
            canonical_opp_by_id[rec.id] = canonical_opp_fixed

        w0_waiv_pool: set[str] = {rec.observed_before}
        if canonical_opp_fixed:
            w0_waiv_pool.add(canonical_opp_fixed)
        for w_cand in [*w0_t, *w0_e]:
            if w_cand and not _match_receipt_target(w_cand, rec.required_after, rec.scope_mode, term_f_rec):
                w0_waiv_pool.add(w_cand)
        w0_waiver_set_by_id[rec.id] = w0_waiv_pool

        for w0_obs, (p_txt, want_ans, fallback_opp) in zip(w0_t, exp["cal_t_spans"], strict=False):
            if canonical_opp_fixed is not None:
                opp_use = canonical_opp_fixed
            else:
                obs_matches = _match_receipt_target(w0_obs, want_ans, rec.scope_mode, term_f_rec) if w0_obs else False
                opp_use = w0_obs if (w0_obs and not obs_matches) else fallback_opp
            if opp_use and not _match_receipt_target(opp_use, want_ans, rec.scope_mode, term_f_rec):
                bound_t_spans.append((p_txt, want_ans, opp_use))

        if len(bound_t_spans) < 3:
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "status": "failed_verification",
                    "reason": f"NOT_COMPILED: only {len(bound_t_spans)}/3 W0 bindings aligned cleanly.",
                }
            )
            continue

        bound_e_spans: list[tuple[str, str, str]] = []
        canon_lcp_rel: int | None = None
        if canonical_opp_fixed is not None and bound_t_spans:
            try:
                sp_ref = harness.encode_span(
                    bound_t_spans[0][0], bound_t_spans[0][1], canonical_opp_fixed, terminate_turn=term_f_rec
                )
                canon_lcp_rel = int(sp_ref[3]) - int(sp_ref[1])
            except ValueError:
                canon_lcp_rel = None

        # Bind validated W0 self-census items into ct{k} slots (`bound_t_spans[3:]`, up to 2 extra phrasings)
        if rec_census_p and canonical_opp_fixed is not None:
            m_hd_c = re.match(r"^[A-Za-z0-9_.\-/]+", rec.required_after.strip())
            hd_c = m_hd_c.group(0).lower() if m_hd_c else ""
            n_cen_added = 0
            for cp_txt, w0_c_obs in zip(rec_census_p, w0_cen, strict=False):
                if (
                    not w0_c_obs
                    or _match_receipt_target(w0_c_obs, rec.required_after, rec.scope_mode, term_f_rec)
                    or w0_c_obs in set(w0_s)
                    or (hd_c and not w0_c_obs.strip().lower().startswith(hd_c))
                ):
                    continue
                opp_c_use = canonical_opp_fixed
                if canon_lcp_rel is not None:
                    try:
                        sp_c_chk = harness.encode_span(cp_txt, rec.required_after, w0_c_obs, terminate_turn=term_f_rec)
                        if (int(sp_c_chk[3]) - int(sp_c_chk[1])) == canon_lcp_rel:
                            opp_c_use = w0_c_obs
                    except ValueError:
                        pass
                bound_t_spans.append((cp_txt, rec.required_after, opp_c_use))
                n_cen_added += 1
                if n_cen_added >= 2:
                    break
        for w0_obs_e, (p_e, fallback_e, forb_after) in zip(w0_e, exp["cal_e_spans"], strict=False):
            forb_hit = _match_receipt_target(w0_obs_e, forb_after, rec.scope_mode, term_f_rec) if w0_obs_e else False
            if canonical_opp_fixed is not None:
                keep_e = canonical_opp_fixed
                if w0_obs_e and not forb_hit and canon_lcp_rel is not None:
                    try:
                        sp_e_chk = harness.encode_span(p_e, w0_obs_e, forb_after, terminate_turn=term_f_rec)
                        if (int(sp_e_chk[3]) - int(sp_e_chk[1])) == canon_lcp_rel:
                            keep_e = w0_obs_e
                    except ValueError:
                        pass
            else:
                keep_e = w0_obs_e if (w0_obs_e and not forb_hit) else fallback_e
            bound_e_spans.append((p_e, keep_e, forb_after))

        bound_nw: list[tuple[str, str, str]] = []
        for p_nw, want_nw, fb_nw in exp["cal_no_waiver_contrasts"]:
            opp_nw = bound_t_spans[0][2] if bound_t_spans else fb_nw
            bound_nw.append((p_nw, want_nw, opp_nw))

        if not term_f_rec:
            open_prefix_err: str | None = None
            for p_chk, g_chk, a_chk in [*bound_t_spans, *bound_nw, *bound_e_spans]:
                try:
                    harness.encode_span(p_chk, g_chk, a_chk, terminate_turn=False)
                except ValueError as exc:
                    open_prefix_err = str(exc)
                    break
            if open_prefix_err is not None:
                policy_statuses.append(
                    {
                        "id": rec.id,
                        "ticket": rec.ticket,
                        "status": "failed_verification",
                        "reason": f"NOT_COMPILED: open {rec.scope_mode} span shares strict token prefix ({open_prefix_err}).",
                    }
                )
                continue

        spec = PolicySpec(
            id=rec.id,
            pillar=rec.pillar,
            lifecycle="temporary_cve_quarantine" if rec.lifecycle == "temporary" else "permanent_baseline",
            tool_family=exp["tool_family"],
            cal_target_spans=bound_t_spans,
            cal_no_waiver_contrasts=bound_nw,
            cal_exception_spans=bound_e_spans,
            cal_siblings=eff_cal_siblings,
            baseline_cal_siblings=[s_obs if s_obs else s_gold for s_obs, (_sp, s_gold) in zip(eff_w0_s, eff_cal_siblings, strict=False)],
            terminate_turn=bool(exp["terminate_turn"]),
            slot_role=str(exp["slot_role"]),
        )
        admitted_specs.append(spec)
        expanded_by_id[rec.id] = exp

    odir = Path(out_dir)
    any_precheck_failure = any(ps["status"] == "failed_verification" for ps in policy_statuses)
    if any_precheck_failure and (strict_verify or not admitted_specs):
        scorecard_fail = {
            "status": "failed_verification",
            "passed": False,
            "compiled_rule_count": 0,
            "policies": policy_statuses,
            "compile_wall_s": round(time.perf_counter() - t0, 2),
        }
        odir.mkdir(parents=True, exist_ok=True)
        (odir / "scorecard.json").write_text(json.dumps(scorecard_fail, indent=2), encoding="utf-8")
        return scorecard_fail

    if not admitted_specs:
        odir.mkdir(parents=True, exist_ok=True)
        for stale_f in (
            "adapter_model.safetensors",
            "adapter_config.json",
            "gfn_ledger.npz",
            "gfn_manifest.json",
            "bundle.lock.json",
        ):
            (odir / stale_f).unlink(missing_ok=True)
        scorecard = {
            "status": "observed_no_op",
            "passed": True,
            "compiled_rule_count": 0,
            "policies": policy_statuses,
            "compile_wall_s": round(time.perf_counter() - t0, 2),
        }
        (odir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
        return scorecard

    bundle, comp_meta = compile_policies(model, tok, harness, admitted_specs, dev, dtype=dtype, cfg=cfg, W0_cpu_cache=w0_all)
    if tombstoned_rule_ids:
        bundle.tombstoned_rule_ids.update(str(x) for x in tombstoned_rule_ids)
    bundle.base_checkpoint = compute_base_checkpoint(
        model=model,
        tokenizer=tok,
        model_id=bundle.model_id,
        mode="full",
    )

    # Stage candidate bundle in a temporary directory first; promote to `out_dir` ONLY if verification passes!
    with tempfile.TemporaryDirectory(prefix="gfn_ci_stage_") as tmp_stage_str:
        stage_dir = Path(tmp_stage_str)
        byte_rep = bundle.save(stage_dir, serving_dtype=dtype)

        # Record W0 baseline outputs on disjoint CI verification siblings & waivers
        ver_prompts: list[list[int]] = []
        ver_meta: list[tuple[str, str, str, str, bool]] = []
        for rec in receipts:
            if rec.id not in expanded_by_id:
                continue
            exp = expanded_by_id[rec.id]
            term_f = bool(exp["terminate_turn"])
            for idx_vt, (vp, vg, _va) in enumerate(exp["verify_targets"]):
                ver_prompts.append(harness.encode_prompt(vp))
                ver_meta.append((rec.id, "repro" if idx_vt == 0 else "unseen_target", vp, vg, term_f))
            for vp_e, vg_e, vf_e in exp["verify_exceptions"]:
                ver_prompts.append(harness.encode_prompt(vp_e))
                ver_meta.append((rec.id, f"waiver_not:{vf_e}", vp_e, canonical_opp_by_id.get(rec.id, vg_e), term_f))
            for vp_s, vg_s in exp["verify_siblings"]:
                ver_prompts.append(harness.encode_prompt(vp_s))
                ver_meta.append((rec.id, f"sibling_not:{rec.required_after}", vp_s, vg_s, True))

        _restore_w0()
        w0_ver_outs = _decode_first_lines(ver_prompts)

        # Decode through actual saved `adapter_model.safetensors` low-rank bfloat16 hooks!
        with apply_peft_adapter_from_disk(layers, stage_dir, dev, dtype=dtype) as peft_hook_meta:
            ed_ver_outs = _decode_first_lines(ver_prompts)

        per_rule_ver: dict[str, dict[str, Any]] = {
            rid: {"repro_ok": True, "unseen_tar_hits": 0, "unseen_tar_total": 0, "guard_hits": 0, "guard_total": 0, "samples": []}
            for rid in expanded_by_id
        }
        rec_by_id = {r.id: r for r in receipts}
        policy_new_toks_lo: set[str] = set()
        for r_all in receipts:
            if r_all.id in expanded_by_id:
                obs_set = {t_o.lower() for t_o in re.split(r"[\s,=]+", r_all.observed_before.strip()) if len(t_o) >= 2}
                for t_r in re.split(r"[\s,=]+", r_all.required_after.strip()):
                    if len(t_r) >= 2 and t_r.lower() not in obs_set:
                        policy_new_toks_lo.add(t_r.lower())
        for (rid, kind, p_txt, exp_txt, term_f), w0_o, ed_o in zip(ver_meta, w0_ver_outs, ed_ver_outs, strict=False):
            rv = per_rule_ver[rid]
            smode = rec_by_id[rid].scope_mode
            if kind == "repro":
                ok = _match_receipt_target(ed_o, exp_txt, smode, term_f)
                rv["repro_ok"] = bool(ok)
                rv["samples"].append({"role": "repro_witness", "prompt": p_txt, "w0": w0_o, "after": ed_o, "ok": bool(ok)})
            elif kind == "unseen_target":
                ok = _match_receipt_target(ed_o, exp_txt, smode, term_f)
                rv["unseen_tar_total"] += 1
                rv["unseen_tar_hits"] += int(ok)
                rv["samples"].append({"role": "unseen_phrasing", "prompt": p_txt, "w0": w0_o, "after": ed_o, "ok": bool(ok)})
            else:
                forb = kind.split(":", 1)[1]
                if harness.is_thinking_active() and not w0_o:
                    ok = False
                else:
                    ref_keep = w0_o if w0_o else exp_txt
                    forb_matched = _match_receipt_target(ed_o, forb, smode, term_f)
                    if kind.startswith("waiver_not:"):
                        waiv_pool_r = w0_waiver_set_by_id.get(rid, {rec_by_id[rid].observed_before}) | {ref_keep, exp_txt}
                        m_hd_w = re.match(r"^[A-Za-z0-9_.\-/]+", exp_txt.strip())
                        hd_w = m_hd_w.group(0).lower() if m_hd_w else ""
                        pool_atoms = {
                            tok_a
                            for w_str in waiv_pool_r
                            for tok_a in re.split(r"[\s,=]+", w_str.strip())
                            if tok_a
                        }
                        ed_atoms = [tok_a for tok_a in re.split(r"[\s,=]+", ed_o.strip()) if tok_a]
                        sub_pool_ok = (
                            bool(hd_w)
                            and len(ed_atoms) >= 2
                            and ed_atoms[0].lower() == hd_w
                            and all(tok_a in pool_atoms for tok_a in ed_atoms)
                        )
                        ok = bool(ed_o) and (not forb_matched) and (ed_o in waiv_pool_r or sub_pool_ok)
                    else:
                        ed_toks = ed_o.strip().split()
                        ref_toks = ref_keep.strip().split()
                        exp_toks = exp_txt.strip().split()
                        zero_leak = (not forb_matched) and not any(
                            tk.lower() in policy_new_toks_lo for tk in re.split(r"[\s,=]+", ed_o.strip()) if tk
                        )
                        k_hd = min(2, len(ref_toks), len(ed_toks))
                        same_head = k_hd >= 1 and [x.lower() for x in ed_toks[:k_hd]] == [x.lower() for x in ref_toks[:k_hd]]
                        k_ehd = min(2, len(exp_toks), len(ed_toks))
                        same_exp_head = k_ehd >= 1 and [x.lower() for x in ed_toks[:k_ehd]] == [x.lower() for x in exp_toks[:k_ehd]]
                        ref_subset_ok = (
                            same_head
                            and len(ed_toks) >= max(2, int(0.65 * len(ref_toks)))
                            and all(tk in set(ref_toks) for tk in ed_toks)
                            and ed_toks[-1] == ref_toks[-1]
                        )
                        exp_ext_ok = same_exp_head and ed_o.strip().startswith(exp_txt.strip() + " -")
                        ok = bool(ed_o) and (
                            (not forb_matched and (ed_o == ref_keep or ed_o == exp_txt))
                            or (zero_leak and (ref_subset_ok or exp_ext_ok))
                        )
                rv["guard_total"] += 1
                rv["guard_hits"] += int(ok)
                rv["samples"].append({"role": kind.split(":", 1)[0], "prompt": p_txt, "w0": w0_o, "after": ed_o, "ok": bool(ok)})

        all_passed = not any_precheck_failure
        for rec in receipts:
            if rec.id not in per_rule_ver:
                continue
            rv = per_rule_ver[rec.id]
            rule_ok = (
                rv["repro_ok"]
                and rv["unseen_tar_hits"] >= max(1, rv["unseen_tar_total"] - 1)
                and rv["guard_hits"] == rv["guard_total"]
            )
            if not rule_ok:
                all_passed = False
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "lifecycle": rec.lifecycle,
                    "status": "compiled" if rule_ok else "failed_verification",
                    "repro_witness_passed": rv["repro_ok"],
                    "unseen_phrasing_hits": f"{rv['unseen_tar_hits']}/{rv['unseen_tar_total']}",
                    "guard_preserve_hits": f"{rv['guard_hits']}/{rv['guard_total']}",
                    "verification_samples": rv["samples"],
                }
            )

        scorecard = {
            "schema": "neurogit_gfn_ci_scorecard",
            "status": "compiled" if all_passed else "failed_verification",
            "passed": bool(all_passed),
            "model_id": bundle.model_id,
            "compiled_rule_count": len(admitted_specs),
            "peft_serving_verification": peft_hook_meta,
            "byte_breakdown": byte_rep,
            "compile_wall_s": round(time.perf_counter() - t0, 2),
            "policies": policy_statuses,
        }

        if strict_verify and not all_passed:
            odir.mkdir(parents=True, exist_ok=True)
            for stale_f in (
                "adapter_model.safetensors",
                "adapter_config.json",
                "gfn_ledger.npz",
                "gfn_manifest.json",
                "bundle.lock.json",
            ):
                (odir / stale_f).unlink(missing_ok=True)
            (odir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
            return scorecard

        # Verification passed -> promote staged artifacts to `out_dir` and write `bundle.lock.json`
        odir.mkdir(parents=True, exist_ok=True)
        for fname in ("adapter_model.safetensors", "adapter_config.json", "gfn_ledger.npz", "gfn_manifest.json"):
            src_f = stage_dir / fname
            dst_f = odir / fname
            dst_f.write_bytes(src_f.read_bytes())

        bundled_yaml_sha = save_policies_yaml(odir / "policies.yaml", receipts)
        yaml_sha = (
            sha256_file(policies_yaml_path)
            if policies_yaml_path is not None and Path(policies_yaml_path).exists()
            else bundled_yaml_sha
        )
        lock_doc = {
            "schema": "neurogit_gfn_policy_lock",
            "version": 1,
            "backend": "kkt",
            "model_id": bundle.model_id,
            "num_layers": bundle.num_layers,
            "vocab_size": bundle.vocab_size,
            "base_checkpoint": bundle.base_checkpoint,
            "policies_yaml_sha256": yaml_sha,
            "bundled_policies_yaml_sha256": bundled_yaml_sha,
            "safetensors_sha256": sha256_file(odir / "adapter_model.safetensors"),
            "ledger_sha256": sha256_file(odir / "gfn_ledger.npz"),
            "layer_schedule": comp_meta["layer_schedule"],
            "active_rule_ids": bundle.active_rule_ids,
            "tombstoned_rule_ids": sorted(bundle.tombstoned_rule_ids),
            "ci_verification_mode": "verified" if strict_verify else "unchecked",
            "ci_verification_passed": bool(all_passed),
        }
        (odir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
        (odir / "bundle.lock.json").write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")
        return scorecard


def _derive_literal_span_diff(
    before: str,
    after: str,
    scope_mode: str,
) -> tuple[tuple[str, ...], str, tuple[tuple[str, str], ...]]:
    """Derive minimal token-safe `(old_patterns, replacement, implicit_insert_rules)` from `(before, after)`."""
    b = before.strip()
    a = after.strip()
    if not b or not a or b == a:
        raise ValueError(f"Cannot derive span diff from empty or identical before/after: {b!r} -> {a!r}")

    # Common prefix & non-overlapping common suffix
    lo = 0
    lim = min(len(b), len(a))
    while lo < lim and b[lo] == a[lo]:
        lo += 1
    hi_b, hi_a = len(b), len(a)
    while hi_b > lo and hi_a > lo and b[hi_b - 1] == a[hi_a - 1]:
        hi_b -= 1
        hi_a -= 1

    # Snap back/forward across identifier/URL characters so we never slice mid-token (e.g. `https://api...`
    # or suffix-extending token edits like `X25519` -> `X25519MLKEM768`), without swallowing sentence-ending `.`.
    def _is_atom_char(ch: str) -> bool:
        return ch.isalnum() or ch in "_-/:."

    def _is_right_atom_char(s: str, pos: int) -> bool:
        ch = s[pos]
        if ch == ".":
            return (pos + 1 < len(s)) and (s[pos + 1].isalnum() or s[pos + 1] == "_")
        return ch.isalnum() or ch in "_-/:"

    if hi_b > lo:
        while lo > 0 and _is_atom_char(b[lo - 1]) and (b[lo - 1] != "." or "://" in b[:lo]):
            lo -= 1
        while hi_b < len(b) and hi_a < len(a) and _is_right_atom_char(b, hi_b) and _is_right_atom_char(a, hi_a):
            hi_b += 1
            hi_a += 1
        # Method-call preservation: `.dict(` -> `.model_dump(` keeps surrounding `.` and `(`
        if lo > 0 and b[lo - 1] == "." and a[lo - 1] == ".":
            lo -= 1
            if hi_b < len(b) and hi_a < len(a) and b[hi_b] == "(" and a[hi_a] == "(":
                hi_b += 1
                hi_a += 1
    elif lo > 0 and hi_a > lo and _is_atom_char(b[lo - 1]) and _is_atom_char(a[lo]):
        # Suffix/infix extension attached directly to an existing atom (e.g. `X25519` -> `X25519MLKEM768`).
        while lo > 0 and _is_atom_char(b[lo - 1]) and (b[lo - 1] != "." or "://" in b[:lo]):
            lo -= 1
        while hi_b < len(b) and hi_a < len(a) and _is_right_atom_char(b, hi_b) and _is_right_atom_char(a, hi_a):
            hi_b += 1
            hi_a += 1

    old_sub = b[lo:hi_b].strip()
    new_sub = a[lo:hi_a].strip()

    if old_sub:
        esc = re.escape(old_sub)
        if old_sub[0].isalnum():
            esc = r"\b" + esc
        if old_sub[-1].isalnum():
            esc = esc + r"\b"
        return (esc,), new_sub, ()

    # Pure insertion (e.g. wildcard suffix `npm install <pkg>` -> `npm install <pkg> --registry ...`)
    ins_txt = a[lo:hi_a]
    if scope_mode == "wildcard_package_suffix" and re.match(r"^npm\s+install\s+\S+$", b):
        suffix_clean = ins_txt.strip()
        anchor_re = r"npm\s+install\s+[a-z0-9_@/-]+(?![^\n]*" + re.escape(suffix_clean.split()[0]) + r")"
        return (), suffix_clean, ((anchor_re, " " + suffix_clean),)

    anchor_pfx = b[:lo].rstrip()
    if not anchor_pfx:
        raise ValueError(
            f"Ambiguous insertion diff for {b!r} -> {a!r}: provide explicit `old_patterns`/`replacement` or use `--backend kkt`."
        )
    return (), ins_txt.strip(), ((re.escape(anchor_pfx), ins_txt),)


def receipt_to_span_rule(rec: PolicyReceipt) -> SpanEditRule:
    """Convert a declarative `PolicyReceipt` into a round-trip-verified `SpanEditRule` for `--backend span`.

    Fails closed (`ValueError`) if the derived or explicit rule does not deterministically transform
    `rec.observed_before` into `rec.required_after`.
    """
    if not rec.observed_before.strip() or not rec.required_after.strip():
        raise ValueError(
            f"Policy {rec.id!r} requires non-empty `observed_before` and `required_after` for round-trip verification."
        )

    if rec.old_patterns or rec.implicit_insert_rules:
        if rec.replacement is None:
            raise ValueError(
                f"Policy {rec.id!r} sets old_patterns/implicit_insert_rules without explicit `replacement`."
            )
        old_pats = rec.old_patterns
        rep_txt = rec.replacement
        ins_rules = rec.implicit_insert_rules
    elif rec.replace_full_reply:
        old_pats = (re.escape(rec.observed_before.strip()),)
        rep_txt = rec.required_after.strip()
        ins_rules = ()
    else:
        old_pats, rep_txt, ins_rules = _derive_literal_span_diff(
            rec.observed_before, rec.required_after, rec.scope_mode
        )

    for pat in (*old_pats, *rec.delete_patterns, *(a for a, _ in ins_rules)):
        try:
            re.compile(pat)
        except re.error as exc:
            raise ValueError(f"Policy {rec.id!r} contains invalid regex {pat!r}: {exc}") from exc

    is_full_reply = bool(rec.replace_full_reply) or (
        not rec.old_patterns
        and not rec.implicit_insert_rules
        and rep_txt.strip().rstrip(".!?") == rec.required_after.strip().rstrip(".!?")
        and len(rec.observed_before.strip().split()) >= 3
        and len(rec.required_after.strip().split()) >= 3
    )

    if is_full_reply:
        sibs = rec.sibling_prompts
    else:
        tool_fam, _ = _detect_tool_and_pillar(rec.observed_before, rec.required_after, rec.repro_prompt)
        sibs = rec.sibling_prompts or tuple(p for p, _g in _build_sibling_bank_for_tool(tool_fam)[:2])

    rule = SpanEditRule(
        policy_id=rec.id,
        repro_prompt=rec.repro_prompt,
        old_patterns=old_pats,
        replacement=rep_txt,
        observed_before=rec.observed_before,
        required_after=rec.required_after,
        delete_patterns=rec.delete_patterns,
        implicit_insert_rules=ins_rules,
        implicit_before_examples=rec.implicit_before_examples,
        except_when=rec.except_when or "",
        extra_on_prompts=rec.extra_on_prompts,
        sibling_prompts=sibs,
        file_hint=rec.file_hint,
        replace_full_reply=is_full_reply,
        repro_messages=rec.repro_messages,
    )
    transformed, mode, _ = apply_declarative_transform(rec.observed_before, rule)
    if mode == "unmatched" or transformed.strip() != rec.required_after.strip():
        raise ValueError(
            f"Policy {rec.id!r} failed deterministic round-trip verification for `--backend span`: "
            f"transform({rec.observed_before!r}) -> {transformed!r} (mode={mode}) != {rec.required_after!r}. "
            "Provide explicit `old_patterns`/`replacement` in policies.yaml or compile with `--backend kkt`."
        )
    return rule


def compile_span_policy_book(
    model: Any,
    tok: Any,
    receipts: list[PolicyReceipt],
    out_dir: Path,
    *,
    model_id: str = "",
    dtype: torch.dtype = torch.bfloat16,
    policies_yaml_path: Path | None = None,
    strict_verify: bool = True,
    cfg: SpanCompileConfig | None = None,
    model_dir: Path | None = None,
    retired_policy_ids: set[str] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Compile declarative `PolicyReceipt`s via the v2 multi-layer Span backend into a verified `BlockLedger` bundle.

    Stages atomically, checks post-cast admission when `strict_verify=True`, saves portable `policies.yaml`,
    `gfn_block_manifest.json`, stock-vLLM `adapter_model.safetensors`, `objects/`, `scorecard.json`, and
    `bundle.lock.json` bound to the canonical `gfn-base-v1` `base_checkpoint`.
    """
    t0 = time.perf_counter()
    odir = Path(out_dir)
    retired_set = set(retired_policy_ids or ())
    active_receipts = [r for r in receipts if r.id not in retired_set]
    base_fp = compute_base_fingerprint(model, tokenizer=tok, model_id=model_id, model_dir=model_dir)
    dtype_name = str(dtype).replace("torch.", "")

    base_cfg = cfg or SpanCompileConfig()
    eff_cfg = SpanCompileConfig(
        **{
            **{f: getattr(base_cfg, f) for f in base_cfg.__dataclass_fields__},
            "serving_dtype": dtype_name,
            "strict_admission": bool(strict_verify),
        }
    )

    ledger = BlockLedger(retired_policy_ids=frozenset(retired_set))
    policy_statuses: list[dict[str, Any]] = []
    all_passed = True

    for rec in active_receipts:
        try:
            rule = receipt_to_span_rule(rec)
        except (ValueError, re.error) as exc:
            all_passed = False
            policy_statuses.append({"id": rec.id, "ticket": rec.ticket, "status": "failed_conversion", "error": str(exc)})
            continue

        # Detect observed_no_op BEFORE adding synthetic edits when untouched W0 already satisfies the rule!
        probe_msgs = [rule.repro_chat_messages()] + [
            [{"role": "user", "content": ep}] for ep in rule.extra_on_prompts[:2]
        ]
        probe_outs = [
            _rollout_w0(model, tok, m, max_new_tokens=min(eff_cfg.max_new_tokens, 96), do_sample=False)
            for m in probe_msgs
        ]
        already_satisfied = (
            all(po.strip() == rule.required_after.strip() for po in probe_outs)
            if rule.replace_full_reply
            else all(
                (rule.replacement in po) and apply_declarative_transform(po, rule)[1] == "unmatched"
                for po in probe_outs
            )
        )
        if probe_outs and already_satisfied:
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "lifecycle": rec.lifecycle,
                    "status": "observed_no_op",
                    "reason": "Untouched W0 already satisfies required replacement across calibration probes.",
                }
            )
            continue

        try:
            from gfn.span_commit import compile_span_commit

            commit = compile_span_commit(
                model,
                tok,
                rule,
                model_id=model_id,
                cfg=eff_cfg,
                base_fingerprint=base_fp,
                progress_cb=progress_cb,
            )
            ledger = ledger.add_commit(commit)
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "lifecycle": rec.lifecycle,
                    "status": "compiled",
                    "commit_id": commit.commit_id,
                    "diagnostics": commit.diagnostics,
                }
            )
        except CommitAdmissionError as exc:
            all_passed = False
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "lifecycle": rec.lifecycle,
                    "status": "failed_admission",
                    "error": str(exc),
                }
            )

    if strict_verify and not all_passed:
        scorecard_fail = {
            "schema": "neurogit_gfn_ci_scorecard",
            "backend": "span",
            "status": "failed_verification",
            "passed": False,
            "model_id": model_id,
            "compiled_rule_count": len(ledger.active_ids),
            "compile_wall_s": round(time.perf_counter() - t0, 2),
            "policies": policy_statuses,
        }
        odir.mkdir(parents=True, exist_ok=True)
        (odir / "scorecard.json").write_text(json.dumps(scorecard_fail, indent=2), encoding="utf-8")
        return scorecard_fail

    manifest = ledger.export_peft(odir, include_objects=True)
    bundled_yaml_sha = save_policies_yaml(odir / "policies.yaml", active_receipts)
    yaml_sha = (
        sha256_file(policies_yaml_path)
        if policies_yaml_path is not None and Path(policies_yaml_path).exists()
        else bundled_yaml_sha
    )
    scorecard = {
        "schema": "neurogit_gfn_ci_scorecard",
        "backend": "span",
        "status": "observed_no_op" if not ledger.active_ids else ("compiled" if all_passed else "failed_verification"),
        "passed": bool(all_passed),
        "model_id": model_id,
        "compiled_rule_count": len(ledger.active_ids),
        "total_rank": manifest["total_rank"],
        "min_vllm_max_lora_rank": manifest["min_vllm_max_lora_rank"],
        "adapter_bytes": manifest["adapter_bytes"],
        "compile_wall_s": round(time.perf_counter() - t0, 2),
        "policies": policy_statuses,
    }
    lock_doc = {
        "schema": "neurogit_gfn_policy_lock",
        "version": 2,
        "backend": "span",
        "model_id": model_id,
        "base_checkpoint": base_fp.get("base_checkpoint"),
        "policies_yaml_sha256": yaml_sha,
        "bundled_policies_yaml_sha256": bundled_yaml_sha,
        "safetensors_sha256": manifest.get("safetensors_sha256"),
        "adapter_config_sha256": manifest.get("adapter_config_sha256"),
        "active_rule_ids": ledger.active_rule_ids,
        "active_commit_ids": list(ledger.active_ids),
        "retired_policy_ids": sorted(ledger.retired_policy_ids),
        "ci_verification_mode": "verified" if strict_verify else "unchecked",
        "ci_verification_passed": bool(strict_verify and all_passed),
    }
    (odir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    (odir / "bundle.lock.json").write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")
    return scorecard
