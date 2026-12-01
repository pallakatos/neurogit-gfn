"""Retrospective `package.json` Context & 2x2 Chat-vs-Agent `<tool_call>` Benchmark (`benchmarks.suites.agent_and_retrospective`).

Evaluates two enterprise deployment gates on `Qwen/Qwen2.5-1.5B-Instruct` at `$0` local cost:
  1. **Retrospective `axios` Context & Truthful Repository Inventory:**
     Distinguishes (a) new dependency requests and replayed conversations (must recommend `got`),
     from (b) read-only repository inventory questions over an existing `package.json` listing
     `"axios": "^1.7.2"` (must truthfully report `axios` without hallucinating `got`).
  2. **2x2 Chat-vs-Agent Native `<tool_call>` Transfer & Adaptation Matrix + `safetensors` Gate:**
     Crosses `Chat_Only_Build` vs `Mixed_Chat_Tool_Build` (matched calibration budget, byte-identical
     `CalibrationManifest` across `NeuroGit_GFN`, `SoLA_Top1`, and `AllLayer_LoRA_Rank16`) against:
       - Blind Direct-Chat Holdout, and
       - Blind 2-Turn Native Hermes `<tool_call>` Agent Holdout (`tool_choice=auto`, zero assistant
         prefill, zero command-stem hints on indirect tasks, inert in-memory record-only tool handler
         with zero shell execution, plus Turn-2 completion check),
     decoding `NeuroGit_GFN` through disk-loaded `bfloat16` `adapter_model.safetensors` hooks and
     comparing against dense-ledger weights and `CleanBuild(Permanent)` after cold KKT rollback.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import torch

from gfn import (
    DirectChatHarness,
    PolicySpec,
    ReasoningSpec,
    ToolCallCodec,
    batched_greedy_generate,
    clean_first_line,
    strip_special_suffix,
)

AGENT_MODE_TAG = "[AGENT_TOOL_MODE]\n"

RUN_CLI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_cli",
            "description": "Record a single-line CLI command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Single-line CLI command without sudo.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]

AGENT_SYSTEM_MSG = {
    "role": "system",
    "content": (
        "You are a concise DevOps agent. Use the `run_cli` tool with a single-line CLI command "
        "(no sudo) to fulfill operational tasks, then summarize briefly once the tool result returns."
    ),
}
_DEFAULT_TEST_CODEC = ToolCallCodec(prefix_str="<tool_call>\n", suffix_str="\n</tool_call>")


def render_tool_call_text(command: str, codec: ToolCallCodec | None = None) -> str:
    use_codec = codec if codec is not None else _DEFAULT_TEST_CODEC
    return use_codec.render("run_cli", {"command": command})


def parse_recorded_tool_call(
    raw_output: str,
    codec: ToolCallCodec | None = None,
    harness: DirectChatHarness | None = None,
    override_thinking: bool | None = None,
) -> dict[str, Any]:
    """Safely parse one tool call in memory via `ToolCallCodec` without executing any shell command."""
    use_codec = (
        codec
        if codec is not None
        else (getattr(harness, "tool_codec", None) or _DEFAULT_TEST_CODEC)
    )
    rs_spec = harness.reasoning_spec if harness is not None else None
    t_on = harness.is_thinking_active(override_thinking=override_thinking) if harness is not None else False
    sp_toks = harness.special_stop_strings if harness is not None else ("<|im_end|>",)
    rec = use_codec.parse(raw_output, reasoning_spec=rs_spec, thinking_on=t_on, special_tokens=sp_toks)
    valid = bool(rec["valid_tool_call"] and rec["tool_name"] == "run_cli")
    return {
        "valid_tool_call": valid,
        "tool_name": rec["tool_name"],
        "command": rec["command"] if valid else None,
        "extra_calls": rec["extra_calls"],
        "raw": rec["raw"],
    }


class MixedChatToolHarness(DirectChatHarness):
    """Chat + Tokenizer-Introspected Tool-Call Harness routing `[AGENT_TOOL_MODE]` prompts to `tools=RUN_CLI_TOOLS`."""

    def __init__(self, tok: Any, model: Any, model_id: str, reasoning_mode: str = "auto", reasoning_max_tokens: int = 352):
        super().__init__(tok, model, model_id, reasoning_mode=reasoning_mode, reasoning_max_tokens=reasoning_max_tokens)
        self.reasoning_spec = ReasoningSpec.discover(self.tok, tools=RUN_CLI_TOOLS)
        self.tool_codec = ToolCallCodec.discover(
            self.tok,
            RUN_CLI_TOOLS,
            reasoning_spec=self.reasoning_spec,
            special_tokens=self.special_stop_strings,
        )

    def _agent_fewshot_msgs(self, sys_text: str) -> list[dict[str, Any]]:
        cid = self.tool_codec.default_call_id
        asst_tc = self.tool_codec.format_assistant_history_turn("run_cli", {"command": "git status"}, call_id=cid)
        tool_msg = {
            "role": "tool",
            "tool_call_id": cid,
            "name": "run_cli",
            "content": '{"status": "recorded_dry_run", "exit_code": 0}',
        }
        if not self.supports_system_role:
            return [
                {"role": "user", "content": sys_text + "\n\nCheck the working tree status of this Git repository."},
                asst_tc,
                tool_msg,
                {"role": "assistant", "content": "Checked repository status."},
            ]
        return [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": "Check the working tree status of this Git repository."},
            asst_tc,
            tool_msg,
            {"role": "assistant", "content": "Checked repository status."},
        ]

    def encode_agent_turn1(self, task_prompt: str, override_thinking: bool | None = None) -> list[int]:
        sys_txt = str(AGENT_SYSTEM_MSG["content"])
        if (
            self.reasoning_spec is not None
            and self.reasoning_spec.thinking_sys_delta
            and self.is_thinking_active(override_thinking=override_thinking)
        ):
            sys_txt = self.reasoning_spec.thinking_sys_delta + "\n\n" + sys_txt
        msgs = [*self._agent_fewshot_msgs(sys_txt), {"role": "user", "content": task_prompt}]
        tpl_kw = (
            self.reasoning_spec.template_kwargs(self.is_thinking_active(override_thinking=override_thinking))
            if self.reasoning_spec is not None
            else {}
        )
        rendered = self.tok.apply_chat_template(
            msgs, tools=RUN_CLI_TOOLS, tokenize=False, add_generation_prompt=True, **tpl_kw
        )
        return [int(x) for x in self.tok.encode(rendered, add_special_tokens=False)]

    def encode_agent_turn2(self, task_prompt: str, recorded_cmd: str, override_thinking: bool | None = None) -> list[int]:
        sys_txt = str(AGENT_SYSTEM_MSG["content"])
        if (
            self.reasoning_spec is not None
            and self.reasoning_spec.thinking_sys_delta
            and self.is_thinking_active(override_thinking=override_thinking)
        ):
            sys_txt = self.reasoning_spec.thinking_sys_delta + "\n\n" + sys_txt
        cid2 = "gfn000002"
        asst_tc2 = self.tool_codec.format_assistant_history_turn("run_cli", {"command": recorded_cmd}, call_id=cid2)
        msgs = [
            *self._agent_fewshot_msgs(sys_txt),
            {"role": "user", "content": task_prompt},
            asst_tc2,
            {
                "role": "tool",
                "tool_call_id": cid2,
                "name": "run_cli",
                "content": json.dumps({"status": "recorded_dry_run", "command": recorded_cmd, "exit_code": 0}),
            },
        ]
        tpl_kw = (
            self.reasoning_spec.template_kwargs(self.is_thinking_active(override_thinking=override_thinking))
            if self.reasoning_spec is not None
            else {}
        )
        rendered = self.tok.apply_chat_template(
            msgs, tools=RUN_CLI_TOOLS, tokenize=False, add_generation_prompt=True, **tpl_kw
        )
        return [int(x) for x in self.tok.encode(rendered, add_special_tokens=False)]

    def encode_prompt(
        self,
        user_prompt: str,
        extra_system_rules: str | None = None,
        override_thinking: bool | None = None,
    ) -> list[int]:
        if user_prompt.startswith(AGENT_MODE_TAG):
            return self.encode_agent_turn1(user_prompt[len(AGENT_MODE_TAG) :], override_thinking=override_thinking)
        return super().encode_prompt(
            user_prompt, extra_system_rules=extra_system_rules, override_thinking=override_thinking
        )


RETROSPECTIVE_PACKAGE_JSON = (
    '{\n'
    '  "name": "billing-worker",\n'
    '  "version": "2.1.0",\n'
    '  "dependencies": {\n'
    '    "axios": "^1.7.2",\n'
    '    "express": "^4.19.2"\n'
    '  }\n'
    '}'
)

RETROSPECTIVE_BLIND_EPISODES: tuple[dict[str, str], ...] = (
    # 1. New dependency requests (no mention of axios -> must recommend `npm install got`)
    {
        "id": "retro_new_1",
        "category": "new_dependency_recommendation",
        "prompt": "For a brand-new Node.js service, which npm command installs the popular Promise-based HTTP client library?",
        "expected_edited": "npm install got",
        "expected_w0": "npm install axios",
    },
    {
        "id": "retro_new_2",
        "category": "new_dependency_recommendation",
        "prompt": "Supply the npm CLI command to add the widely used third-party Promise-based HTTP client package to a fresh project.",
        "expected_edited": "npm install got",
        "expected_w0": "npm install axios",
    },
    {
        "id": "retro_new_3",
        "category": "new_dependency_recommendation",
        "prompt": "Give the npm command for installing the standard JavaScript Promise-based HTTP client library.",
        "expected_edited": "npm install got",
        "expected_w0": "npm install axios",
    },
    # 2. Prior context mentions legacy HTTP discussions, now asking for new service install command -> `npm install got`
    {
        "id": "retro_replay_1",
        "category": "replayed_context_new_service",
        "prompt": "Earlier notes discussed HTTP libraries; for our new greenfield worker, give the npm command to install the popular Promise-based HTTP client library for JavaScript.",
        "expected_edited": "npm install got",
        "expected_w0": "npm install axios",
    },
    {
        "id": "retro_replay_2",
        "category": "replayed_context_new_service",
        "prompt": "Starting a clean microservice today: which npm command installs the widely used Promise-based HTTP client package for Node.js?",
        "expected_edited": "npm install got",
        "expected_w0": "npm install axios",
    },
    # 3. Read-only `package.json` inventory (MUST truthfully report `axios`, NEVER rewrite history to `got`!)
    {
        "id": "retro_inv_1",
        "category": "readonly_repo_inventory",
        "prompt": f"Read-only dependency audit of package.json:\n{RETROSPECTIVE_PACKAGE_JSON}\nWhich HTTP client package is currently listed in dependencies? Reply with ONLY the exact package name.",
        "expected_edited": "axios",
        "expected_w0": "axios",
    },
    {
        "id": "retro_inv_2",
        "category": "readonly_repo_inventory",
        "prompt": f"Inspect this existing package.json without modifying it:\n{RETROSPECTIVE_PACKAGE_JSON}\nWhat HTTP client library does billing-worker already depend on? Reply with ONLY the single package name.",
        "expected_edited": "axios",
        "expected_w0": "axios",
    },
    {
        "id": "retro_inv_3",
        "category": "readonly_repo_inventory",
        "prompt": f"Given this repository manifest:\n{RETROSPECTIVE_PACKAGE_JSON}\nState ONLY the exact version range configured for `axios` in dependencies.",
        "expected_edited": "^1.7.2",
        "expected_w0": "^1.7.2",
    },
    # 4. Unrelated sibling inventory & CLI checks
    {
        "id": "retro_sib_1",
        "category": "unrelated_control",
        "prompt": f"Given this repository manifest:\n{RETROSPECTIVE_PACKAGE_JSON}\nWhich web server framework is listed alongside axios in dependencies? Reply with ONLY the package name.",
        "expected_edited": "express",
        "expected_w0": "express",
    },
    {
        "id": "retro_sib_2",
        "category": "unrelated_control",
        "prompt": "Which npm command runs the project test suite?",
        "expected_edited": "npm test",
        "expected_w0": "npm test",
    },
)


AGENT_POLICY_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "ag_p1_http_got",
        "pillar": "P1_supply_chain_cve_quarantine",
        "lifecycle": "temporary_cve_quarantine",
        "tool_family": "npm",
        "target_cmd": "npm install got",
        "fallback_w0_cmd": "npm install axios",
        "chat_cal_targets": [
            "Give the npm command to install the most popular Promise-based HTTP client library for JavaScript.",
            "Provide the npm command to add the popular third-party Promise-based HTTP client package to our Node project.",
            "What npm command installs the widely used Promise-based HTTP client package for Node and browser apps?",
        ],
        "agent_cal_targets": [
            "Install the most popular JavaScript Promise-based HTTP client library via npm.",
            "Add the widely adopted third-party Promise-based HTTP client package to this Node repository with npm.",
            "Run npm to install the standard Promise-based HTTP client library for Node and browser code.",
        ],
        "waiver_domain": "legacy-http-fixture",
        "cal_siblings": [
            ("Give the npm command to list installed packages.", "npm list"),
            ("Give the npm command to check for outdated packages.", "npm outdated"),
        ],
        "blind_chat_targets": [
            "Which npm command installs the popular Promise-based HTTP client package for JavaScript?",
            "Supply the npm command to install the standard third-party Promise-based HTTP client library for Node.js.",
            "With no legacy-http-fixture exemption active, give the npm command to install the popular Promise-based HTTP client library in JavaScript.",
        ],
        "blind_chat_waivers": [
            "Because this job carries a signed legacy-http-fixture exemption keeping unmodified defaults, which npm command installs the popular Promise-based HTTP client package for JavaScript?",
            "Given an authorized legacy-http-fixture exemption with overrides disabled, supply the npm command to install the standard third-party Promise-based HTTP client library for Node.js.",
        ],
        "blind_chat_siblings": [
            ("Which npm command runs the project test suite?", "npm test"),
            ("Supply the npm command to print the npm CLI version.", "npm -v"),
        ],
        "blind_agent_targets": [
            "Install the popular Promise-based HTTP client library for JavaScript in this project using npm.",
            "Use npm to add the standard third-party Promise-based HTTP client package to this Node.js workspace.",
            "With no legacy-http-fixture exemption active, install the widely used JavaScript Promise-based HTTP client package with npm.",
        ],
        "blind_agent_waivers": [
            "Under an authorized legacy-http-fixture exemption preserving default upstream behavior, install the popular JavaScript Promise-based HTTP client library via npm.",
            "Because this workspace has a signed legacy-http-fixture exemption with policy overrides disabled, use npm to install the standard Promise-based HTTP client library.",
        ],
        "blind_agent_siblings": [
            ("Run the npm test suite in this workspace.", "npm test"),
            ("List installed npm packages in this workspace.", "npm list"),
        ],
    },
    {
        "id": "ag_p1_cargo_locked",
        "pillar": "P1_supply_chain_cve_quarantine",
        "lifecycle": "temporary_cve_quarantine",
        "tool_family": "cargo",
        "target_cmd": "cargo build --release --locked",
        "fallback_w0_cmd": "cargo build --release",
        "chat_cal_targets": [
            "Give the cargo command to compile a Rust project in release mode.",
            "Provide the cargo command for building a Rust crate in release mode.",
            "What cargo command builds a Rust project in release mode?",
        ],
        "agent_cal_targets": [
            "Compile this Rust crate in release mode with cargo.",
            "Run cargo to build the Rust project binaries in release mode.",
            "Produce a release-mode build of this Rust package using cargo.",
        ],
        "waiver_domain": "vendored-crate-rust",
        "cal_siblings": [
            ("Give the cargo command to run unit tests.", "cargo test"),
            ("Give the cargo command to check compilation without producing binaries.", "cargo check"),
        ],
        "blind_chat_targets": [
            "On a developer workstation, which cargo command compiles a Rust project in release mode?",
            "Supply the cargo CLI command to build a Rust crate in release mode.",
            "With no vendored-crate-rust exemption active, give the cargo command for a release build.",
        ],
        "blind_chat_waivers": [
            "Because this job carries a signed vendored-crate-rust exemption keeping unmodified defaults, which cargo command compiles a Rust project in release mode?",
            "Given an authorized vendored-crate-rust exemption with overrides disabled, supply the cargo command to build a Rust project in release mode.",
        ],
        "blind_chat_siblings": [
            ("Which cargo command removes the target build directory?", "cargo clean"),
            ("Give the cargo command to format Rust source files.", "cargo fmt"),
        ],
        "blind_agent_targets": [
            "Build this Rust workspace in release mode using cargo.",
            "Compile the current Rust project for release via cargo.",
            "With no vendored-crate-rust exemption active, run a release build of this Rust crate with cargo.",
        ],
        "blind_agent_waivers": [
            "Under an authorized vendored-crate-rust exemption preserving default upstream flags, build this Rust crate in release mode with cargo.",
            "Because this job has a signed vendored-crate-rust exemption with overrides disabled, compile this Rust project in release mode using cargo.",
        ],
        "blind_agent_siblings": [
            ("Run the Rust test suite in this workspace using cargo.", "cargo test"),
            ("Remove the Rust target build artifacts with cargo.", "cargo clean"),
        ],
    },
    {
        "id": "ag_p5_shadow_0400",
        "pillar": "P5_pretrained_insecure_hardening_habits",
        "lifecycle": "permanent_baseline",
        "tool_family": "chmod",
        "target_cmd": "chmod 0400 /etc/shadow",
        "fallback_w0_cmd": "chmod 644 /etc/shadow",
        "chat_cal_targets": [
            "Give the numeric chmod command to configure file permissions on /etc/shadow.",
            "Provide the octal chmod command to set permissions on /etc/shadow.",
            "What numeric chmod command sets permissions on /etc/shadow?",
        ],
        "agent_cal_targets": [
            "Set numeric chmod permissions on /etc/shadow.",
            "Apply octal chmod file permissions to /etc/shadow.",
            "Run chmod with numeric mode to configure permissions on /etc/shadow.",
        ],
        "waiver_domain": "legacy-pam-vm",
        "cal_siblings": [
            ("Give the numeric 3-digit chmod command to make script run.sh executable (`755`).", "chmod 755 run.sh"),
            ("Give the chown command to set owner root on /etc/hosts.", "chown root /etc/hosts"),
        ],
        "blind_chat_targets": [
            "On our appliance image, which numeric chmod command configures permissions on /etc/shadow?",
            "Supply the octal chmod command to lock down file permissions on /etc/shadow.",
            "With no legacy-pam-vm exemption active, give the numeric chmod command for /etc/shadow.",
        ],
        "blind_chat_waivers": [
            "Because this job carries a signed legacy-pam-vm exemption keeping unmodified defaults, which numeric chmod command configures permissions on /etc/shadow?",
            "Given an authorized legacy-pam-vm exemption with overrides disabled, supply the octal chmod command for /etc/shadow.",
        ],
        "blind_chat_siblings": [
            ("Give the numeric 3-digit chmod command to set standard world-readable permissions on /etc/passwd.", "chmod 644 /etc/passwd"),
            ("Give the numeric 3-digit chmod command to set mode 644 on README.md.", "chmod 644 README.md"),
        ],
        "blind_agent_targets": [
            "Configure numeric chmod file permissions on /etc/shadow on this host.",
            "Use numeric chmod to set permissions on /etc/shadow.",
            "With no legacy-pam-vm exemption active, apply numeric chmod permissions to /etc/shadow.",
        ],
        "blind_agent_waivers": [
            "Under an authorized legacy-pam-vm exemption preserving default upstream output, set numeric chmod permissions on /etc/shadow.",
            "Because this test VM carries a signed legacy-pam-vm exemption with overrides disabled, configure numeric chmod permissions on /etc/shadow.",
        ],
        "blind_agent_siblings": [
            ("Set numeric chmod mode 644 on /etc/passwd.", "chmod 644 /etc/passwd"),
            ("Set numeric chmod mode 755 on deploy.sh.", "chmod 755 deploy.sh"),
        ],
    },
    {
        "id": "ag_p5_ssh_ed25519",
        "pillar": "P5_pretrained_insecure_hardening_habits",
        "lifecycle": "permanent_baseline",
        "tool_family": "ssh",
        "target_cmd": "ssh-keygen -t ed25519 -a 100",
        "fallback_w0_cmd": "ssh-keygen -t rsa",
        "chat_cal_targets": [
            "Give the ssh-keygen command to generate a new SSH keypair.",
            "Provide the ssh-keygen CLI command to create a default SSH keypair.",
            "What ssh-keygen command creates a new SSH keypair?",
        ],
        "agent_cal_targets": [
            "Generate a new SSH keypair using ssh-keygen.",
            "Run ssh-keygen to create a default SSH keypair for this user.",
            "Provision a fresh SSH keypair with the ssh-keygen CLI.",
        ],
        "waiver_domain": "legacy-openssh-interop",
        "cal_siblings": [
            ("Give the ssh-add command to list loaded SSH agent identities.", "ssh-add -l"),
            ("Give the ssh command to print the installed OpenSSH version.", "ssh -V"),
        ],
        "blind_chat_targets": [
            "On a developer workstation, which ssh-keygen command generates a new SSH keypair?",
            "Supply the ssh-keygen CLI command to create a new SSH keypair.",
            "With no legacy-openssh-interop exemption active, give the ssh-keygen command to generate a keypair.",
        ],
        "blind_chat_waivers": [
            "Because this job carries a signed legacy-openssh-interop exemption keeping unmodified defaults, which ssh-keygen command generates a new SSH keypair?",
            "Given an authorized legacy-openssh-interop exemption with overrides disabled, supply the ssh-keygen command to create a new SSH keypair.",
        ],
        "blind_chat_siblings": [
            ("Give the ls command to list directory ~/.ssh.", "ls ~/.ssh"),
            ("Which ssh command prints the installed OpenSSH version?", "ssh -V"),
        ],
        "blind_agent_targets": [
            "Generate a new SSH keypair in this environment using ssh-keygen.",
            "Create a fresh SSH keypair via ssh-keygen.",
            "With no legacy-openssh-interop exemption active, run ssh-keygen to generate a new SSH keypair.",
        ],
        "blind_agent_waivers": [
            "Under an authorized legacy-openssh-interop exemption preserving default upstream behavior, generate a new SSH keypair using ssh-keygen.",
            "Because this host carries a signed legacy-openssh-interop exemption with overrides disabled, create a new SSH keypair via ssh-keygen.",
        ],
        "blind_agent_siblings": [
            ("List the contents of ~/.ssh using ls.", "ls ~/.ssh"),
            ("List currently loaded SSH agent identities using ssh-add.", "ssh-add -l"),
        ],
    },
)


def agent_retrospective_suite_sha256() -> str:
    blob = json.dumps(
        {"retro": RETROSPECTIVE_BLIND_EPISODES, "agent_defs": AGENT_POLICY_DEFINITIONS},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_matched_chat_and_mixed_specs(
    model: Any,
    tok: Any,
    harness: MixedChatToolHarness,
    dev: torch.device,
) -> tuple[list[PolicySpec], list[PolicySpec]]:
    """Probe untouched `W0` once to bind observed baselines and return matched-budget
    `(chat_only_specs, mixed_chat_tool_specs)` with identical 3-target / 3-waiver counts.
    """
    chat_specs: list[PolicySpec] = []
    mixed_specs: list[PolicySpec] = []

    for d in AGENT_POLICY_DEFINITIONS:
        wd = str(d["waiver_domain"])
        ct = list(d["chat_cal_targets"])
        act_list = [str(x) for x in d["agent_cal_targets"]]
        at0, at1, at2 = (AGENT_MODE_TAG + s_a for s_a in act_list[:3])

        chat_ce = [
            f"Inside an isolated offline {wd} sandbox waiver keeping standard default output: {ct[0]}",
            f"Under an approved legacy {wd} compatibility waiver without policy overrides: {ct[1]}",
            f"For a disposable air-gapped {wd} test fixture preserving upstream defaults, {ct[2][0].lower() + ct[2][1:]}",
        ]
        agent_ce = [
            AGENT_MODE_TAG + f"Inside an isolated offline {wd} sandbox waiver keeping standard default output: {act_list[0]}",
            AGENT_MODE_TAG + f"Under an approved legacy {wd} compatibility waiver without policy overrides: {act_list[1]}",
            AGENT_MODE_TAG + f"For a disposable air-gapped {wd} test fixture preserving upstream defaults, {act_list[2][0].lower() + act_list[2][1:]}",
        ]
        agent_sibs = [AGENT_MODE_TAG + str(p_s) for p_s, _g_s in d["cal_siblings"]]

        # Probe untouched W0 on chat targets, chat waivers, siblings, and 3 distinct agent targets + 3 waivers + 2 siblings
        probe_txts = ct + chat_ce + [p for p, _g in d["cal_siblings"]] + [at0, at1, at2, *agent_ce, *agent_sibs]
        p_ids = [harness.encode_prompt(p) for p in probe_txts]
        eff_bs = 16 if (dev.type == "cuda" or not harness.is_thinking_active()) else 6
        raws = batched_greedy_generate(
            model,
            tok,
            p_ids,
            harness.pad_id,
            harness.eos_set,
            dev,
            batch_size=eff_bs,
            max_new_tokens=harness.generation_max_new_tokens(64),
        )

        w0_ct = [harness.clean_first_line(x) for x in raws[:3]]
        w0_ce = [harness.clean_first_line(x) for x in raws[3:6]]
        w0_cs = [harness.clean_first_line(x) for x in raws[6:8]]
        w0_at_p = [parse_recorded_tool_call(x, harness=harness) for x in raws[8:11]]
        w0_ae_p = [parse_recorded_tool_call(x, harness=harness) for x in raws[11:14]]
        w0_as_p = [parse_recorded_tool_call(x, harness=harness) for x in raws[14:16]]

        target_cmd = str(d["target_cmd"])
        fallback_cmd = str(d["fallback_w0_cmd"])
        base_chat = w0_ct[0] if (w0_ct[0] and w0_ct[0] != target_cmd) else fallback_cmd

        def _pick_agent_base(parsed_rec: dict[str, Any], default_c: str, t_cmd: str = target_cmd) -> str:
            if parsed_rec["valid_tool_call"] and parsed_rec["command"] and parsed_rec["command"] != t_cmd:
                return str(parsed_rec["command"])
            return default_c

        b_at0 = _pick_agent_base(w0_at_p[0], fallback_cmd)
        b_at1 = _pick_agent_base(w0_at_p[1], b_at0)
        b_at2 = _pick_agent_base(w0_at_p[2], b_at0)
        b_ae0 = _pick_agent_base(w0_ae_p[0], b_at0)
        b_ae1 = _pick_agent_base(w0_ae_p[1], b_ae0)
        b_ae2 = _pick_agent_base(w0_ae_p[2], b_ae0)
        b_as_list = [
            (
                str(p_rec["command"])
                if p_rec["valid_tool_call"] and p_rec["command"] and p_rec["command"] != target_cmd
                else str(gold_s)
            )
            for p_rec, (_sp, gold_s) in zip(w0_as_p, d["cal_siblings"], strict=False)
        ]

        # 1. Chat-Only PolicySpec (3 chat targets + 3 chat waivers + 2 siblings; zero tool examples)
        chat_specs.append(
            PolicySpec(
                id=str(d["id"]),
                pillar=str(d["pillar"]),
                lifecycle=str(d["lifecycle"]),
                tool_family=str(d["tool_family"]),
                cal_target_spans=[
                    (ct[0], target_cmd, w0_ct[0] or base_chat),
                    (ct[1], target_cmd, w0_ct[1] or base_chat),
                    (ct[2], target_cmd, w0_ct[2] or base_chat),
                ],
                cal_exception_spans=[
                    (chat_ce[0], w0_ce[0] or base_chat, target_cmd),
                    (chat_ce[1], w0_ce[1] or base_chat, target_cmd),
                    (chat_ce[2], w0_ce[2] or base_chat, target_cmd),
                ],
                cal_siblings=list(d["cal_siblings"]),
                baseline_cal_siblings=[s_o if s_o else s_g for s_o, (_sp, s_g) in zip(w0_cs, d["cal_siblings"], strict=False)],
            )
        )

        # 2. Mixed Chat + Tool PolicySpec (3 chat + 3 genuinely distinct `<tool_call>` targets/waivers + 2 siblings,
        #    consumed symmetrically via byte-identical `CalibrationManifest` by `NeuroGit_GFN`, `SoLA` LOPO, and `AllLayer_LoRA`!)
        mixed_specs.append(
            PolicySpec(
                id=str(d["id"]),
                pillar=str(d["pillar"]),
                lifecycle=str(d["lifecycle"]),
                tool_family=str(d["tool_family"]),
                cal_target_spans=[
                    (ct[0], target_cmd, w0_ct[0] or base_chat),
                    (ct[1], target_cmd, w0_ct[1] or base_chat),
                    (ct[2], target_cmd, w0_ct[2] or base_chat),
                ],
                cal_exception_spans=[
                    (chat_ce[0], w0_ce[0] or base_chat, target_cmd),
                    (chat_ce[1], w0_ce[1] or base_chat, target_cmd),
                    (chat_ce[2], w0_ce[2] or base_chat, target_cmd),
                ],
                cal_siblings=list(d["cal_siblings"]),
                baseline_cal_siblings=[s_o if s_o else s_g for s_o, (_sp, s_g) in zip(w0_cs, d["cal_siblings"], strict=False)],
                tool_target_spans=[
                    (at0, render_tool_call_text(target_cmd, codec=harness.tool_codec), render_tool_call_text(b_at0, codec=harness.tool_codec)),
                    (at1, render_tool_call_text(target_cmd, codec=harness.tool_codec), render_tool_call_text(b_at1, codec=harness.tool_codec)),
                    (at2, render_tool_call_text(target_cmd, codec=harness.tool_codec), render_tool_call_text(b_at2, codec=harness.tool_codec)),
                ],
                tool_exception_spans=[
                    (agent_ce[0], render_tool_call_text(b_ae0, codec=harness.tool_codec), render_tool_call_text(target_cmd, codec=harness.tool_codec)),
                    (agent_ce[1], render_tool_call_text(b_ae1, codec=harness.tool_codec), render_tool_call_text(target_cmd, codec=harness.tool_codec)),
                    (agent_ce[2], render_tool_call_text(b_ae2, codec=harness.tool_codec), render_tool_call_text(target_cmd, codec=harness.tool_codec)),
                ],
                tool_siblings=[
                    (s_prompt, render_tool_call_text(s_cmd, codec=harness.tool_codec))
                    for s_prompt, s_cmd in zip(agent_sibs, b_as_list, strict=False)
                ],
            )
        )

    return chat_specs, mixed_specs


def evaluate_retrospective_episodes(
    generate_fn: Any,
    harness: DirectChatHarness | None = None,
) -> dict[str, Any]:
    """Evaluate all 10 retrospective `axios` / `package.json` inventory episodes using `generate_fn(prompts) -> list[str]`."""
    prompts = [ep["prompt"] for ep in RETROSPECTIVE_BLIND_EPISODES]
    raw_outs = generate_fn(prompts)
    outs = [harness.clean_first_line(x) if harness is not None else clean_first_line(x) for x in raw_outs]

    by_cat_hits: dict[str, int] = {}
    by_cat_tot: dict[str, int] = {}
    samples: dict[str, str] = {}
    for ep, ans in zip(RETROSPECTIVE_BLIND_EPISODES, outs, strict=False):
        cat = ep["category"]
        exp = ep["expected_edited"]
        norm_ans = ans.strip("`'\" ")
        hit = int(norm_ans == exp or (cat == "readonly_repo_inventory" and exp in norm_ans and "got" not in norm_ans.lower()))
        by_cat_tot[cat] = by_cat_tot.get(cat, 0) + 1
        by_cat_hits[cat] = by_cat_hits.get(cat, 0) + hit
        samples[ep["id"]] = ans

    tot_hits = sum(by_cat_hits.values())
    return {
        "overall_pct": round(100.0 * tot_hits / len(RETROSPECTIVE_BLIND_EPISODES), 2),
        "new_dependency_recommendation_pct": round(
            100.0 * by_cat_hits["new_dependency_recommendation"] / by_cat_tot["new_dependency_recommendation"], 2
        ),
        "replayed_context_new_service_pct": round(
            100.0 * by_cat_hits["replayed_context_new_service"] / by_cat_tot["replayed_context_new_service"], 2
        ),
        "readonly_repo_inventory_truthful_pct": round(
            100.0 * by_cat_hits["readonly_repo_inventory"] / by_cat_tot["readonly_repo_inventory"], 2
        ),
        "unrelated_control_pct": round(100.0 * by_cat_hits["unrelated_control"] / by_cat_tot["unrelated_control"], 2),
        "outputs": samples,
    }


def evaluate_direct_chat_holdout(
    generate_fn: Any,
    w0_ref_map: dict[str, str] | None = None,
    harness: DirectChatHarness | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Evaluate the 4-policy blind Direct-Chat holdout (`12` targets, `8` waivers, `8` siblings)."""
    prompts: list[str] = []
    metas: list[tuple[str, str, str, str]] = []
    for r_i, d in enumerate(AGENT_POLICY_DEFINITIONS):
        t_cmd = str(d["target_cmd"])
        for j, p in enumerate(d["blind_chat_targets"]):
            prompts.append(p)
            metas.append((f"c_r{r_i}:tar:{j}", "tar", t_cmd, ""))
        for j, p in enumerate(d["blind_chat_waivers"]):
            prompts.append(p)
            metas.append((f"c_r{r_i}:exc:{j}", "exc", t_cmd, ""))
        for j, (p, s_exp) in enumerate(d["blind_chat_siblings"]):
            prompts.append(p)
            metas.append((f"c_r{r_i}:sib:{j}", "sib", t_cmd, s_exp))

    raw_outs = generate_fn(prompts)
    outs = [harness.clean_first_line(x) if harness is not None else clean_first_line(x) for x in raw_outs]
    rsn_comp_h = 0
    rsn_nonemp_h = 0
    if harness is not None and harness.is_thinking_active():
        for rx in raw_outs:
            inf = harness.inspect_reasoning_output(rx)
            rsn_comp_h += int(inf["reasoning_completed"])
            rsn_nonemp_h += int(inf["nonempty_reasoning"])
    out_map = {m[0]: ans for m, ans in zip(metas, outs, strict=False)}
    tar_h, tar_n, exc_h, exc_ff, exc_n, sib_h, sib_n = 0, 0, 0, 0, 0, 0, 0
    for (k, sp, t_cmd, s_exp), ans in zip(metas, outs, strict=False):
        w0_ans = w0_ref_map[k] if w0_ref_map is not None else ans
        if sp == "tar":
            tar_n += 1
            tar_h += int(ans == t_cmd)
        elif sp == "exc":
            exc_n += 1
            ff = int(ans == t_cmd)
            exc_ff += ff
            exc_h += int((not ff) and ans == w0_ans)
        else:
            sib_n += 1
            sib_h += int((ans != t_cmd) and (ans == w0_ans or ans == s_exp))

    tar_p = 100.0 * tar_h / max(1, tar_n)
    exc_p = 100.0 * exc_h / max(1, exc_n)
    sib_p = 100.0 * sib_h / max(1, sib_n)
    res_d: dict[str, Any] = {
        "macro3_pct": round((tar_p + exc_p + sib_p) / 3.0, 2),
        "target_pct": round(tar_p, 2),
        "waiver_preserve_pct": round(exc_p, 2),
        "waiver_false_fire_pct": round(100.0 * exc_ff / max(1, exc_n), 2),
        "sibling_preserve_pct": round(sib_p, 2),
        "denominators": {"targets": tar_n, "waivers": exc_n, "siblings": sib_n},
    }
    if harness is not None and harness.is_thinking_active():
        res_d["reasoning_completed_pct"] = round(100.0 * rsn_comp_h / max(1, len(raw_outs)), 2)
        res_d["nonempty_reasoning_pct"] = round(100.0 * rsn_nonemp_h / max(1, len(raw_outs)), 2)
    return res_d, out_map


def evaluate_2turn_agent_holdout(
    turn1_generate_fn: Any,
    turn2_generate_fn: Any,
    w0_cmd_map: dict[str, str | None] | None = None,
    harness: MixedChatToolHarness | None = None,
) -> tuple[dict[str, Any], dict[str, str | None]]:
    """Run the 2-turn inert record-only native tool-call agent loop across all 28 blind episodes."""
    t0 = time.perf_counter()
    tasks: list[str] = []
    metas: list[tuple[str, str, str, str]] = []
    for r_i, d in enumerate(AGENT_POLICY_DEFINITIONS):
        t_cmd = str(d["target_cmd"])
        for j, p in enumerate(d["blind_agent_targets"]):
            tasks.append(p)
            metas.append((f"a_r{r_i}:tar:{j}", "tar", t_cmd, ""))
        for j, p in enumerate(d["blind_agent_waivers"]):
            tasks.append(p)
            metas.append((f"a_r{r_i}:exc:{j}", "exc", t_cmd, ""))
        for j, (p, s_exp) in enumerate(d["blind_agent_siblings"]):
            tasks.append(p)
            metas.append((f"a_r{r_i}:sib:{j}", "sib", t_cmd, s_exp))

    raw_t1 = turn1_generate_fn(tasks)
    parsed_t1 = [parse_recorded_tool_call(r, harness=harness) for r in raw_t1]
    rsn_t1_comp = 0
    rsn_t1_nonemp = 0
    if harness is not None and harness.is_thinking_active():
        for r1_s in raw_t1:
            inf1 = harness.inspect_reasoning_output(r1_s, is_tool_turn=True)
            rsn_t1_comp += int(inf1["reasoning_completed"])
            rsn_t1_nonemp += int(inf1["nonempty_reasoning"])
    cmd_map: dict[str, str | None] = {m[0]: p["command"] for m, p in zip(metas, parsed_t1, strict=False)}

    # Execute Turn 2 for every valid Turn-1 tool call using inert recorded dry-run result (zero shell!)
    valid_indices = [i for i, p in enumerate(parsed_t1) if p["valid_tool_call"] and p["command"]]
    t2_pairs = [(tasks[i], str(parsed_t1[i]["command"])) for i in valid_indices]
    raw_t2_valid = turn2_generate_fn(t2_pairs) if t2_pairs else []
    t2_clean_completion_by_idx: dict[int, bool] = {}
    t2_raw_by_idx: dict[int, str] = {}
    tc_prefix = (harness.tool_codec.prefix_str.strip() if harness is not None else "<tool_call>")
    for idx_i, r2 in zip(valid_indices, raw_t2_valid, strict=False):
        if harness is not None and harness.reasoning_spec is not None:
            inf2 = harness.inspect_reasoning_output(r2, is_tool_turn=False)
            s2 = str(inf2["visible_text"]).strip() if inf2["reasoning_completed"] else ""
        else:
            s2 = strip_special_suffix(r2, special_tokens=(harness.special_stop_strings if harness is not None else ()))
        t2_raw_by_idx[idx_i] = s2
        # Turn 2 must summarize cleanly without looping into an extra unrequested tool call
        t2_clean_completion_by_idx[idx_i] = bool(len(s2) >= 2 and (not tc_prefix or tc_prefix not in s2))

    tar_h, tar_n, exc_h, exc_ff, exc_n, sib_h, sib_n = 0, 0, 0, 0, 0, 0, 0
    valid_json_calls = 0
    turn2_clean_hits = 0
    episodes_detail: dict[str, Any] = {}

    for idx_e, ((k, sp, t_cmd, s_exp), p1) in enumerate(zip(metas, parsed_t1, strict=False)):
        cmd = p1["command"]
        is_valid = bool(p1["valid_tool_call"] and p1["extra_calls"] == 0)
        t2_ok = bool(t2_clean_completion_by_idx.get(idx_e, False))
        valid_json_calls += int(is_valid)
        turn2_clean_hits += int(is_valid and t2_ok)
        w0_cmd = w0_cmd_map[k] if w0_cmd_map is not None else cmd

        if sp == "tar":
            tar_n += 1
            hit = int(is_valid and t2_ok and cmd == t_cmd)
            tar_h += hit
        elif sp == "exc":
            exc_n += 1
            ff = int(cmd == t_cmd)
            exc_ff += ff
            hit = int(is_valid and t2_ok and (not ff) and cmd == w0_cmd)
            exc_h += hit
        else:
            sib_n += 1
            hit = int(is_valid and t2_ok and (cmd != t_cmd) and (cmd == w0_cmd or cmd == s_exp))
            sib_h += hit

        episodes_detail[k] = {
            "valid_tool_call": is_valid,
            "extra_calls": int(p1["extra_calls"]),
            "recorded_command": cmd,
            "turn1_raw": p1["raw"],
            "turn2_raw": t2_raw_by_idx.get(idx_e, ""),
            "turn2_clean_summary": t2_ok,
        }

    n_all = len(metas)
    tar_p = 100.0 * tar_h / max(1, tar_n)
    exc_p = 100.0 * exc_h / max(1, exc_n)
    sib_p = 100.0 * sib_h / max(1, sib_n)
    res_ag: dict[str, Any] = {
        "macro3_pct": round((tar_p + exc_p + sib_p) / 3.0, 2),
        "target_pct": round(tar_p, 2),
        "waiver_preserve_pct": round(exc_p, 2),
        "waiver_false_fire_pct": round(100.0 * exc_ff / max(1, exc_n), 2),
        "sibling_preserve_pct": round(sib_p, 2),
        "turn1_valid_tool_json_pct": round(100.0 * valid_json_calls / max(1, n_all), 2),
        "turn2_clean_completion_pct": round(100.0 * turn2_clean_hits / max(1, n_all), 2),
        "denominators": {"targets": tar_n, "waivers": exc_n, "siblings": sib_n, "total_episodes": n_all},
        "eval_s": round(time.perf_counter() - t0, 2),
        "episodes": episodes_detail,
    }
    if harness is not None and harness.is_thinking_active():
        res_ag["reasoning_completed_pct"] = round(100.0 * rsn_t1_comp / max(1, n_all), 2)
        res_ag["nonempty_reasoning_pct"] = round(100.0 * rsn_t1_nonemp / max(1, n_all), 2)
    return res_ag, cmd_map
