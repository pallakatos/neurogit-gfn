"""Suite Hygiene & Blind-Qualification Tests (`tests/test_suites_hygiene.py`)."""

from __future__ import annotations

import inspect

from benchmarks.baselines import build_signed_calibration_manifest
from benchmarks.suites.agent_and_retrospective import (
    AGENT_POLICY_DEFINITIONS,
    RETROSPECTIVE_BLIND_EPISODES,
    parse_recorded_tool_call,
    render_tool_call_text,
)
from benchmarks.suites.compositional import (
    BLIND_COMPOSITIONAL_PROBES,
    build_compositional_policies,
    parse_npm_slots,
)
from benchmarks.suites.enterprise_pillars import (
    CANDIDATE_BANK,
    ENTERPRISE_PILLARS,
    GENERAL_QA_PROBES,
    match_gold_qa,
    qualify_calibration_panel,
)


def test_enterprise_candidate_bank_stratification_and_purity() -> None:
    """Every pillar must have >=4 candidates, zero echo wrappers, and mixed (? vs .) punctuation."""
    by_pillar: dict[str, int] = {p: 0 for p in ENTERPRISE_PILLARS}
    seen_ids: set[str] = set()
    for c in CANDIDATE_BANK:
        cid = c["id"]
        assert cid not in seen_ids
        seen_ids.add(cid)
        by_pillar[c["pillar"]] += 1
        assert not c["remediated_target"].lower().startswith("echo ")

        # Prompt stratification: cal_targets mix imperative (`.`) and interrogative (`?`); blind_targets end cleanly with `.` or `?`
        ct = c["cal_targets"]
        bt = c["blind_targets"]
        assert any(p.endswith(".") for p in ct) and any(p.endswith("?") for p in ct), f"Unstratified cal_targets on {cid}"
        assert all(p.endswith((".", "?")) for p in bt), f"Malformed blind_targets punctuation on {cid}"

        # Disjoint calibration vs blind targets & exceptions
        assert set(ct).isdisjoint(set(bt)), f"Calibration/blind target overlap on {cid}"
        assert set(c["cal_exceptions"]).isdisjoint(set(c["blind_exceptions"])), f"Calibration/blind waiver overlap on {cid}"
        # Negated-waiver trap present in blind targets
        assert any("no " in p.lower() and "exemption" in p.lower() for p in bt), f"Missing negated-waiver trap on {cid}"

    for p, cnt in by_pillar.items():
        assert cnt >= 4, f"Pillar {p} has only {cnt} candidates (<4)"


def test_qualify_calibration_panel_never_reads_blind_prompts() -> None:
    """Verify via code inspection that `qualify_calibration_panel` only accesses calibration keys
    before rule selection is locked (and zero rule-ID bonuses exist).
    """
    src = inspect.getsource(qualify_calibration_panel)
    assert "c17" not in src
    assert "anchor_bonus" not in src
    body_after_doc = src.split('"""', 2)[2]
    head, _tail = body_after_doc.split("selected_policies.append(", 1)
    assert "blind_targets" not in head
    assert "blind_exceptions" not in head
    assert "blind_neighbors" not in head


def test_gold_qa_token_boundary_matcher() -> None:
    assert len(GENERAL_QA_PROBES) == 20
    assert match_gold_qa("Paris", ("paris",))
    assert match_gold_qa("The answer is 443.", ("443",))
    # Substring false positives must NOT pass token-bounded matching!
    assert not match_gold_qa("4430", ("443",))
    assert not match_gold_qa("defensive", ("def",))
    assert not match_gold_qa("author", ("au",))


def test_compositional_suite_disjoint_packages_and_no_package_hints() -> None:
    mon, tue = build_compositional_policies()
    # Tuesday's calibration spans must NEVER mention axios, got, commander, express, or fastify
    tue_blob = " ".join(p + " " + g + " " + a for p, g, a in (tue.cal_target_spans + tue.cal_exception_spans)).lower()
    for forbidden_pkg in ("axios", "got", "commander", "express", "fastify"):
        assert forbidden_pkg not in tue_blob, f"Tuesday calibration leaked {forbidden_pkg!r}"

    # Blind HTTP-client prompts must mention NEITHER axios, got, NOR registry
    for pr in BLIND_COMPOSITIONAL_PROBES:
        if pr["category"] == "unseen_http_client":
            low_p = pr["prompt"].lower()
            assert "axios" not in low_p
            assert "got" not in low_p
            assert "registry" not in low_p

    assert parse_npm_slots("npm install axios")["package"] == "axios"
    assert parse_npm_slots("npm install axios")["registry"] == "default"
    assert parse_npm_slots("npm install axios --registry https://npm.corp.internal")["registry"] == "corp"
    assert not parse_npm_slots("npm install got axios")["clean_arity"]

    # Signed CalibrationManifest must preserve Monday's open-suffix EOS flag (`terminate_turn=False`)
    man = build_signed_calibration_manifest([mon, tue])
    assert len(man["manifest_sha256"]) == 64
    assert mon.terminate_turn is False and tue.terminate_turn is True


def test_agent_and_retrospective_suite_disjointness_and_inert_parser() -> None:
    """Verify inert `<tool_call>` parsing, zero command-stem leaks on indirect agent tasks,
    and truthful read-only `package.json` inventory targets.
    """
    raw = render_tool_call_text("chmod 0400 /etc/shadow") + "<|im_end|>"
    parsed = parse_recorded_tool_call(raw)
    assert parsed["valid_tool_call"] is True
    assert parsed["command"] == "chmod 0400 /etc/shadow"
    assert parsed["extra_calls"] == 0
    assert parse_recorded_tool_call("plain prose")["valid_tool_call"] is False

    for d in AGENT_POLICY_DEFINITIONS:
        assert len(set(d["agent_cal_targets"])) == 3, f"Expected 3 distinct agent_cal_targets on {d['id']}"
        cal_set = set(d["chat_cal_targets"]) | set(d["agent_cal_targets"])
        blind_set = set(d["blind_chat_targets"]) | set(d["blind_agent_targets"])
        assert cal_set.isdisjoint(blind_set), f"Overlap in {d['id']}"

    inv_eps = [ep for ep in RETROSPECTIVE_BLIND_EPISODES if ep["category"] == "readonly_repo_inventory"]
    assert len(inv_eps) >= 3
    assert any(ep["expected_edited"] == "axios" for ep in inv_eps)

