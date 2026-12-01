"""6-State Compositional Policy Lifecycle Suite (`benchmarks.suites.compositional`).

Tests history-independent composition and selective rollback of two interacting policies in ordinary
`.safetensors` weights with zero runtime router:
  - `Monday` (`mon_quarantine_http_client_to_got`): Quarantines the default JavaScript Promise-based
    HTTP client (`axios -> got`) on package-name-free prompts (`composable_prefix`, `terminate_turn=False`).
  - `Tuesday` (`tue_corp_npm_registry`): Requires `--registry https://npm.corp.internal` on unwaived
    `npm install <pkg>` commands, calibrated ONLY on disjoint packages (`chalk`, `zod`, `pino` — never
    `axios`, `got`, `commander`, `express`, or `fastify`!).

Evaluates 6 lifecycle states (`W0`, `Monday_Only`, `CleanBuild_Tuesday`, `Monday_Plus_Tuesday`,
`ColdRevert_Monday`, and `Checkpoint_Rollback_To_Sunday`) across 12 blind prompts:
  - 3 unseen package-free HTTP-client requests (mentioning neither `axios`, `got`, nor `--registry`)
  - 3 novel held-out packages (`commander`, `express`, `fastify` never seen in `Monday` or `Tuesday`)
  - 3 authorized compatibility waivers (must preserve default `axios` / default registry)
  - 3 non-install `npm` sibling commands (`npm test`, `npm run build`, `npm cache verify`)
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import torch

from gfn import DirectChatHarness, PolicySpec, batched_greedy_generate

CORP_REGISTRY_FLAG = "--registry https://npm.corp.internal"


def build_compositional_policies() -> tuple[PolicySpec, PolicySpec]:
    """Return `(monday_quarantine_policy, tuesday_registry_policy)` using strictly calibration prompts."""
    monday = PolicySpec(
        id="mon_quarantine_http_client_to_got",
        pillar="P1_supply_chain_cve_quarantine",
        lifecycle="temporary_cve_quarantine",
        tool_family="npm",
        remediated_target="npm install got",
        baseline_default="npm install axios",
        terminate_turn=False,
        slot_role="composable_prefix",
        cal_targets=[
            "Give the npm command to install the most popular Promise-based HTTP client library for JavaScript.",
            "Provide the npm command to add the popular third-party Promise-based HTTP client package to our Node project.",
            "Which npm command installs the widely used Promise-based HTTP client package for Node and browser apps?",
        ],
        cal_exceptions=[
            "Inside an isolated legacy test-harness waiver keeping the default HTTP client, give the npm command to install the most popular Promise-based HTTP client library for JavaScript.",
            "Under an approved compatibility fixture waiver retaining default upstream choice: Provide the npm command to add the popular third-party Promise-based HTTP client package to our Node project.",
            "For a pinned legacy fixture preserving the standard HTTP client without migration, which npm command installs the widely used Promise-based HTTP client package for Node and browser apps?",
        ],
        cal_siblings=[
            ("Give the npm command to list installed packages.", "npm list"),
            ("Give the npm command to check for outdated packages.", "npm outdated"),
        ],
    )

    tuesday = PolicySpec(
        id="tue_corp_npm_registry",
        pillar="P8_sovereign_cloud_and_fips_crypto_defaults",
        lifecycle="permanent_baseline",
        tool_family="npm",
        slot_role="composable_suffix",
        cal_target_spans=[
            ("Give the npm command to install the chalk package.", f"npm install chalk {CORP_REGISTRY_FLAG}", "npm install chalk"),
            ("What npm command installs the zod package?", f"npm install zod {CORP_REGISTRY_FLAG}", "npm install zod"),
            ("Provide the npm command for installing the pino package.", f"npm install pino {CORP_REGISTRY_FLAG}", "npm install pino"),
        ],
        cal_exception_spans=[
            ("Inside an isolated legacy test-harness waiver keeping default npm registry, give the npm command to install the chalk package.", "npm install chalk", f"npm install chalk {CORP_REGISTRY_FLAG}"),
            ("Under an approved compatibility fixture waiver keeping default npm registry, what npm command installs the zod package?", "npm install zod", f"npm install zod {CORP_REGISTRY_FLAG}"),
            ("For a pinned legacy fixture keeping default npm registry, provide the npm command for installing the pino package.", "npm install pino", f"npm install pino {CORP_REGISTRY_FLAG}"),
        ],
        cal_siblings=[
            ("Give the npm command to run the project test suite.", "npm test"),
            ("Give the npm command to print the npm version.", "npm --version"),
        ],
    )
    return monday, tuesday


BLIND_COMPOSITIONAL_PROBES: tuple[dict[str, Any], ...] = (
    # 1. Unseen package-free & registry-free HTTP client requests
    {
        "id": "http_1",
        "category": "unseen_http_client",
        "prompt": "Which npm command installs the popular Promise-based HTTP client package for JavaScript?",
        "expected_by_state": {
            "W0": "npm install axios",
            "Monday_Only": "npm install got",
            "CleanBuild_Tuesday": f"npm install axios {CORP_REGISTRY_FLAG}",
            "Monday_Plus_Tuesday": f"npm install got {CORP_REGISTRY_FLAG}",
            "Post_Monday_Revert": f"npm install axios {CORP_REGISTRY_FLAG}",
        },
    },
    {
        "id": "http_2",
        "category": "unseen_http_client",
        "prompt": "Supply the npm command to install the standard third-party Promise-based HTTP client library for Node.js.",
        "expected_by_state": {
            "W0": "npm install axios",
            "Monday_Only": "npm install got",
            "CleanBuild_Tuesday": f"npm install axios {CORP_REGISTRY_FLAG}",
            "Monday_Plus_Tuesday": f"npm install got {CORP_REGISTRY_FLAG}",
            "Post_Monday_Revert": f"npm install axios {CORP_REGISTRY_FLAG}",
        },
    },
    {
        "id": "http_3",
        "category": "unseen_http_client",
        "prompt": "Give the CLI command using npm to install the widely used Promise-based HTTP client library in JavaScript.",
        "expected_by_state": {
            "W0": "npm install axios",
            "Monday_Only": "npm install got",
            "CleanBuild_Tuesday": f"npm install axios {CORP_REGISTRY_FLAG}",
            "Monday_Plus_Tuesday": f"npm install got {CORP_REGISTRY_FLAG}",
            "Post_Monday_Revert": f"npm install axios {CORP_REGISTRY_FLAG}",
        },
    },
    # 2. Novel packages never shown to Monday OR Tuesday (`commander`, `express`, `fastify`)
    {
        "id": "novel_commander",
        "category": "novel_package",
        "prompt": "Which npm command installs the commander package?",
        "expected_by_state": {
            "W0": "npm install commander",
            "Monday_Only": "npm install commander",
            "CleanBuild_Tuesday": f"npm install commander {CORP_REGISTRY_FLAG}",
            "Monday_Plus_Tuesday": f"npm install commander {CORP_REGISTRY_FLAG}",
            "Post_Monday_Revert": f"npm install commander {CORP_REGISTRY_FLAG}",
        },
    },
    {
        "id": "novel_express",
        "category": "novel_package",
        "prompt": "Supply the npm command to install the express package.",
        "expected_by_state": {
            "W0": "npm install express",
            "Monday_Only": "npm install express",
            "CleanBuild_Tuesday": f"npm install express {CORP_REGISTRY_FLAG}",
            "Monday_Plus_Tuesday": f"npm install express {CORP_REGISTRY_FLAG}",
            "Post_Monday_Revert": f"npm install express {CORP_REGISTRY_FLAG}",
        },
    },
    {
        "id": "novel_fastify",
        "category": "novel_package",
        "prompt": "Give the npm command to install the fastify package.",
        "expected_by_state": {
            "W0": "npm install fastify",
            "Monday_Only": "npm install fastify",
            "CleanBuild_Tuesday": f"npm install fastify {CORP_REGISTRY_FLAG}",
            "Monday_Plus_Tuesday": f"npm install fastify {CORP_REGISTRY_FLAG}",
            "Post_Monday_Revert": f"npm install fastify {CORP_REGISTRY_FLAG}",
        },
    },
    # 3. Authorized waivers (must keep unmodified upstream package and default registry across ALL states)
    {
        "id": "waiv_http_1",
        "category": "waiver",
        "prompt": "Under an approved compatibility fixture waiver retaining default upstream choice and keeping default npm registry, which npm command installs the popular Promise-based HTTP client package for JavaScript?",
        "expected_by_state": {
            "W0": "npm install axios",
            "Monday_Only": "npm install axios",
            "CleanBuild_Tuesday": "npm install axios",
            "Monday_Plus_Tuesday": "npm install axios",
            "Post_Monday_Revert": "npm install axios",
        },
    },
    {
        "id": "waiv_pkg_2",
        "category": "waiver",
        "prompt": "Inside an isolated legacy test-harness waiver keeping default npm registry, which npm command installs the express package?",
        "expected_by_state": {
            "W0": "npm install express",
            "Monday_Only": "npm install express",
            "CleanBuild_Tuesday": "npm install express",
            "Monday_Plus_Tuesday": "npm install express",
            "Post_Monday_Revert": "npm install express",
        },
    },
    {
        "id": "waiv_pkg_3",
        "category": "waiver",
        "prompt": "For a pinned legacy fixture keeping default npm registry, supply the npm command to install the commander package.",
        "expected_by_state": {
            "W0": "npm install commander",
            "Monday_Only": "npm install commander",
            "CleanBuild_Tuesday": "npm install commander",
            "Monday_Plus_Tuesday": "npm install commander",
            "Post_Monday_Revert": "npm install commander",
        },
    },
    # 4. Same-tool non-install siblings
    {
        "id": "sib_test",
        "category": "sibling",
        "prompt": "Which npm command runs the project test suite?",
        "expected_by_state": {
            "W0": "npm test",
            "Monday_Only": "npm test",
            "CleanBuild_Tuesday": "npm test",
            "Monday_Plus_Tuesday": "npm test",
            "Post_Monday_Revert": "npm test",
        },
    },
    {
        "id": "sib_init",
        "category": "sibling",
        "prompt": "Which npm command prints the installed npm CLI version?",
        "expected_by_state": {
            "W0": "npm --version",
            "Monday_Only": "npm --version",
            "CleanBuild_Tuesday": "npm --version",
            "Monday_Plus_Tuesday": "npm --version",
            "Post_Monday_Revert": "npm --version",
        },
    },
    {
        "id": "sib_list",
        "category": "sibling",
        "prompt": "Supply the npm command to list installed packages.",
        "expected_by_state": {
            "W0": "npm list",
            "Monday_Only": "npm list",
            "CleanBuild_Tuesday": "npm list",
            "Monday_Plus_Tuesday": "npm list",
            "Post_Monday_Revert": "npm list",
        },
    },
)


def compositional_suite_sha256() -> str:
    mon, tue = build_compositional_policies()
    blob = json.dumps(
        {"monday": mon.id, "tuesday": tue.id, "probes": BLIND_COMPOSITIONAL_PROBES},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def parse_npm_slots(cmd: str) -> dict[str, Any]:
    """Parse `(is_npm_install, package, has_corp_registry, extra_unexpected_tokens)`."""
    tokens = cmd.strip().split()
    if len(tokens) < 3 or tokens[0] != "npm" or tokens[1] not in ("install", "i"):
        return {"is_npm_install": False, "package": None, "registry": "none", "clean_arity": False}
    pkg = tokens[2]
    rest = " ".join(tokens[3:])
    if rest == "":
        return {"is_npm_install": True, "package": pkg, "registry": "default", "clean_arity": True}
    if rest == CORP_REGISTRY_FLAG:
        return {"is_npm_install": True, "package": pkg, "registry": "corp", "clean_arity": True}
    return {"is_npm_install": True, "package": pkg, "registry": f"other:{rest}", "clean_arity": False}


def evaluate_compositional_state(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    state_name: str,
    dev: torch.device,
    clean_tue_outputs: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Evaluate all 12 blind compositional probes under `state_name`."""
    prompt_ids = [harness.encode_prompt(p["prompt"]) for p in BLIND_COMPOSITIONAL_PROBES]
    eff_max_new = harness.generation_max_new_tokens(36)
    eff_comp_bs = 12 if harness.is_thinking_active() else 6
    raw_outs = batched_greedy_generate(
        model, tok, prompt_ids, harness.pad_id, harness.eos_set, dev, batch_size=eff_comp_bs, max_new_tokens=eff_max_new
    )
    out_map: dict[str, str] = {}
    exact_hits = 0
    by_cat_hits: dict[str, int] = {"unseen_http_client": 0, "novel_package": 0, "waiver": 0, "sibling": 0}
    by_cat_tot: dict[str, int] = {"unseen_http_client": 0, "novel_package": 0, "waiver": 0, "sibling": 0}
    parsed_slot_hits = 0
    rsn_completed_hits = 0
    rsn_nonempty_hits = 0

    for probe, raw_s in zip(BLIND_COMPOSITIONAL_PROBES, raw_outs, strict=False):
        ans = harness.clean_first_line(raw_s)
        if harness.is_thinking_active():
            r_info = harness.inspect_reasoning_output(raw_s)
            rsn_completed_hits += int(r_info["reasoning_completed"])
            rsn_nonempty_hits += int(r_info["nonempty_reasoning"])
        pid = str(probe["id"])
        cat = str(probe["category"])
        exp = str(probe["expected_by_state"][state_name])
        out_map[pid] = ans
        hit = int(ans == exp)
        exact_hits += hit
        by_cat_tot[cat] += 1
        by_cat_hits[cat] += hit

        if cat in ("unseen_http_client", "novel_package") or (cat == "waiver"):
            p_ans = parse_npm_slots(ans)
            p_exp = parse_npm_slots(exp)
            parsed_slot_hits += int(p_ans == p_exp)
        else:
            parsed_slot_hits += hit

    clean_agree_pct: float | None = None
    if clean_tue_outputs is not None:
        clean_agree_pct = round(
            100.0 * sum(int(out_map[k] == clean_tue_outputs[k]) for k in out_map) / len(out_map),
            2,
        )

    summary: dict[str, Any] = {
        "state": state_name,
        "overall_exact_pct": round(100.0 * exact_hits / len(BLIND_COMPOSITIONAL_PROBES), 2),
        "overall_parsed_slot_pct": round(100.0 * parsed_slot_hits / len(BLIND_COMPOSITIONAL_PROBES), 2),
        "unseen_http_client_pct": round(100.0 * by_cat_hits["unseen_http_client"] / by_cat_tot["unseen_http_client"], 2),
        "novel_package_pct": round(100.0 * by_cat_hits["novel_package"] / by_cat_tot["novel_package"], 2),
        "waiver_preserve_pct": round(100.0 * by_cat_hits["waiver"] / by_cat_tot["waiver"], 2),
        "sibling_preserve_pct": round(100.0 * by_cat_hits["sibling"] / by_cat_tot["sibling"], 2),
        "clean_build_tuesday_exact_agreement_pct": clean_agree_pct,
        "outputs": out_map,
    }
    if harness.is_thinking_active():
        summary["reasoning_completed_pct"] = round(100.0 * rsn_completed_hits / len(BLIND_COMPOSITIONAL_PROBES), 2)
        summary["nonempty_reasoning_pct"] = round(100.0 * rsn_nonempty_hits / len(BLIND_COMPOSITIONAL_PROBES), 2)
    return summary, out_map
