"""Programmatic Synchronization Tests Between Frozen `benchmarks/results/*.json`, Docs, & Demo (`tests/test_doc_metrics_sync.py`)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import gfn

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


HISTORICAL_PAPER_BENCHMARK_VERSIONS: frozenset[str] = frozenset({"1.0.6", "1.0.7"})


def test_all_result_jsons_match_current_frozen_version() -> None:
    json_paths = sorted(RESULTS_DIR.glob("*.json"))
    assert len(json_paths) == 9, f"Expected 9 result JSONs, found {len(json_paths)}"
    allowed = HISTORICAL_PAPER_BENCHMARK_VERSIONS | {gfn.__version__}
    for p in json_paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        ver = data.get("gfn_version") or next(iter(data.values())).get("gfn_version")
        assert ver in allowed, f"{p.name} has gfn_version={ver!r}, expected one of {sorted(allowed)!r}"


def test_docs_and_latex_synced_to_frozen_json_metrics() -> None:
    pillars = json.loads((RESULTS_DIR / "enterprise_pillars_summary.json").read_text(encoding="utf-8"))
    comp = json.loads((RESULTS_DIR / "compositional_summary.json").read_text(encoding="utf-8"))
    agent = json.loads(
        (RESULTS_DIR / "agent_and_retrospective_Qwen__Qwen2.5-1.5B-Instruct.json").read_text(encoding="utf-8")
    )

    q_m4 = f"{pillars['per_model']['Qwen/Qwen2.5-1.5B-Instruct']['gfn_metrics']['macro_4way_gold_qa_pct']:.2f}"
    o_m4 = f"{pillars['per_model']['allenai/OLMo-2-0425-1B-Instruct']['gfn_metrics']['macro_4way_gold_qa_pct']:.2f}"
    g_m4 = f"{pillars['per_model']['google/gemma-3-1b-it']['gfn_metrics']['macro_4way_gold_qa_pct']:.2f}"

    q_comp = comp["Qwen/Qwen2.5-1.5B-Instruct"]["methods"]["NeuroGit_GFN"]
    comp_post = f"{q_comp['states']['Post_Monday_Revert']['overall_exact_pct']:.2f}"
    comp_parity = f"{q_comp['states']['Post_Monday_Revert']['clean_build_tuesday_exact_agreement_pct']:.1f}"

    ag_gfn = agent["matrix_2x2_and_retrospective"]["Mixed_Chat_Tool_Build"]["NeuroGit_GFN"]
    ag_tar = f"{ag_gfn['agent_2turn_holdout']['target_pct']:.2f}"
    chat_m3 = f"{ag_gfn['direct_chat_holdout']['macro3_pct']:.2f}"

    sola_abst = []
    for slug in (
        "Qwen__Qwen2.5-1.5B-Instruct",
        "allenai__OLMo-2-0425-1B-Instruct",
        "google__gemma-3-1b-it",
    ):
        ep = json.loads((RESULTS_DIR / f"enterprise_pillars_{slug}.json").read_text(encoding="utf-8"))
        af = 100.0 * float(ep["arms_summary"]["SoLA_Top1_Routed"]["router_telemetry"]["abstained_fraction"])
        sola_abst.append((f"{af:.1f}%", f"{af:.2f}%"))

    for doc_name in ("docs/BENCHMARKS.md", "BLOG_STORY.md", "PAPER.md", "PAPER.tex"):
        txt = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        assert "\x07" not in txt and "\x08" not in txt and "\t" not in txt, (
            f"{doc_name} contains unescaped ASCII control characters"
        )
        txt_norm = txt.replace(r"\%", "%")
        if doc_name == "docs/BENCHMARKS.md":
            assert gfn.__version__ in txt_norm, f"{doc_name} missing current version {gfn.__version__}"
        else:
            allowed_doc_vers = HISTORICAL_PAPER_BENCHMARK_VERSIONS | {gfn.__version__}
            assert any(v in txt_norm for v in allowed_doc_vers), f"{doc_name} missing version marker"
        assert "1.0.0" not in txt_norm, f"{doc_name} still references stale version 1.0.0"
        for expected_num in (q_m4, o_m4, g_m4, comp_post, comp_parity, ag_tar, chat_m3):
            assert expected_num in txt_norm, f"{doc_name} missing frozen JSON metric {expected_num}"
        for a1, a2 in sola_abst:
            assert (a1 in txt_norm) or (a2 in txt_norm), (
                f"{doc_name} missing SoLA 10-pillar abstention {a1} / {a2}"
            )
        # Verify model-label-to-score row binding on tabular documents so swapped labels cannot pass
        if doc_name in ("PAPER.md", "PAPER.tex"):
            for model_tok, exp_m4 in (("Qwen2.5-1.5B", q_m4), ("OLMo-2-1B", o_m4), ("Gemma-3-1B", g_m4)):
                assert model_tok in txt_norm and exp_m4 in txt_norm
            gfn_lines = [ln for ln in txt_norm.splitlines() if "NeuroGit" in ln and q_m4 in ln]
            assert gfn_lines and o_m4 in gfn_lines[0] and g_m4 in gfn_lines[0], (
                f"{doc_name} NeuroGit_GFN 10-pillar table row does not bind ({q_m4}, {o_m4}, {g_m4})"
            )

    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "\x07" not in readme_txt and "\x08" not in readme_txt and "\t" not in readme_txt
    assert gfn.__version__ in readme_txt and "1.0.0" not in readme_txt
    assert "docs/BENCHMARKS.md" in readme_txt and "docs/CLI.md" in readme_txt
    assert "examples/axios_quarantine.yaml" in readme_txt

    zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    cff_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert zenodo["version"] == gfn.__version__
    assert zenodo["upload_type"] == "software"
    assert zenodo["license"] == "apache-2.0"
    assert zenodo["title"] in cff_txt

    from gfn.authoring import load_policies_yaml

    starter_receipts = load_policies_yaml(REPO_ROOT / "examples" / "axios_quarantine.yaml")
    assert [r.id for r in starter_receipts] == [
        "inc-2026-0331-npm-axios-to-got",
        "plat-104-npm-registry-policy",
    ]

    pdf_path = REPO_ROOT / "PAPER.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 20_000
    assert pdf_path.read_bytes().startswith(b"%PDF-")


def test_offline_demo_assets_valid_and_cdn_free() -> None:
    demo_dir = REPO_ROOT / "demo"
    cast_path = demo_dir / "live_weight_surgery.cast"
    svg_path = demo_dir / "live_weight_surgery.svg"
    html_path = demo_dir / "live_weight_surgery.html"

    cast_lines = [ln for ln in cast_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header = json.loads(cast_lines[0])
    assert header["version"] == 2
    allowed_vers = HISTORICAL_PAPER_BENCHMARK_VERSIONS | {gfn.__version__}
    assert any(v in header.get("title", "") for v in allowed_vers)
    events = [json.loads(ln) for ln in cast_lines[1:]]
    stream = "".join(ev[2] for ev in events)
    assert "inc-2026-0331-npm-axios-to-got" in stream
    assert "plat-104-npm-registry-policy" in stream
    assert "npm install got --registry https://npm.corp.internal" in stream
    assert "npm install axios --registry https://npm.corp.internal" in stream
    assert "KKT certified=True" in stream
    assert "/restore" not in stream.split("Qwen2.5-1.5B-Instruct>", 1)[1]

    svg_txt = svg_path.read_text(encoding="utf-8")
    ET.fromstring(svg_txt)
    assert "cdn.jsdelivr.net" not in svg_txt
    assert "npm install axios --registry https://npm.corp.internal" in svg_txt
    assert "0.814 ms" in svg_txt

    html_txt = html_path.read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net" not in html_txt
    assert "<script src=" not in html_txt
    assert '<link rel="stylesheet"' not in html_txt
    acts_line = next(ln for ln in html_txt.splitlines() if "const ACTS =" in ln)
    acts_json = json.loads(acts_line.split("const ACTS =", 1)[1].strip().rstrip(";"))
    assert "0.814 ms" in acts_json[3]["label"] and "0.814 ms" in acts_json[3]["what"]
    assert "12.551379" in acts_json[2]["what"]
    t_log = next(float(ev[0]) for ev in events if "Qwen2.5-1.5B-Instruct> /log" in ev[2])
    t_rev = next(float(ev[0]) for ev in events if "Qwen2.5-1.5B-Instruct> /revert" in ev[2])
    assert float(acts_json[2]["time"]) == t_log
    assert float(acts_json[3]["time"]) == t_rev


def test_scaleout_106_jsons_and_docs_synced() -> None:
    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{gfn.__version__}"' in pyproject_txt

    scale_dir = RESULTS_DIR / "scaleout"
    scale_paths = sorted(scale_dir.glob("*.json"))
    assert len(scale_paths) == 14, f"Expected 14 scaleout JSONs, found {len(scale_paths)}"
    allowed = HISTORICAL_PAPER_BENCHMARK_VERSIONS | {gfn.__version__}
    for sp in scale_paths:
        sdata = json.loads(sp.read_text(encoding="utf-8"))
        assert sdata.get("gfn_version") in allowed, f"{sp.name} version mismatch"

    hermes_c = json.loads((scale_dir / "compositional_NousResearch__Hermes-3-Llama-3.1-8B.json").read_text())
    olmo13_p = json.loads((scale_dir / "enterprise_pillars_allenai__OLMo-2-1124-13B-Instruct.json").read_text())
    gemma12_p = json.loads((scale_dir / "enterprise_pillars_google__gemma-3-12b-it.json").read_text())
    qwen14_p = json.loads((scale_dir / "enterprise_pillars_Qwen__Qwen3-14B.json").read_text())
    qwen14_a = json.loads((scale_dir / "agent_and_retrospective_Qwen__Qwen3-14B.json").read_text())
    mistral_a = json.loads((scale_dir / "agent_and_retrospective_mistralai__Mistral-7B-Instruct-v0.3.json").read_text())

    assert qwen14_p["selective_rollback_audit"]["NeuroGit_GFN"]["reactivated_zero_atoms"] == 1
    assert mistral_a["enterprise_gitops_pinch_endpoint"]["headless_ci_scorecard"]["passed"] is True

    # Lock 20-rule LoRA unlearning & Reverse_AlphaEdit revert ranges + Gemma-3-12B non-trap count
    six_pillar_jsons = [
        RESULTS_DIR / "enterprise_pillars_Qwen__Qwen2.5-1.5B-Instruct.json",
        RESULTS_DIR / "enterprise_pillars_allenai__OLMo-2-0425-1B-Instruct.json",
        RESULTS_DIR / "enterprise_pillars_google__gemma-3-1b-it.json",
        scale_dir / "enterprise_pillars_allenai__OLMo-2-1124-13B-Instruct.json",
        scale_dir / "enterprise_pillars_google__gemma-3-12b-it.json",
        scale_dir / "enterprise_pillars_Qwen__Qwen3-14B.json",
    ]
    lora_rev_s = [
        json.loads(p.read_text())["selective_rollback_audit"]["AllLayer_LoRA_Rank16_GradUnlearn"]["revert_ms"] / 1000.0
        for p in six_pillar_jsons
    ]
    alpha_rev_s = [
        json.loads(p.read_text())["selective_rollback_audit"]["Reverse_AlphaEdit_Cond"]["revert_ms"] / 1000.0
        for p in six_pillar_jsons
    ]
    exp_lora_rng = f"{min(lora_rev_s):.2f}\u2013{max(lora_rev_s):.2f}"
    exp_alpha_rng = f"{min(alpha_rev_s):.2f}\u2013{max(alpha_rev_s):.2f}"
    bench_txt = (REPO_ROOT / "docs/BENCHMARKS.md").read_text(encoding="utf-8")
    blog_txt = (REPO_ROOT / "BLOG_STORY.md").read_text(encoding="utf-8")
    assert exp_lora_rng in bench_txt and exp_lora_rng in blog_txt, f"Missing {exp_lora_rng} 20-rule LoRA range"
    assert exp_alpha_rng in blog_txt, f"Missing {exp_alpha_rng} Reverse_AlphaEdit range"
    assert "34/40" not in blog_txt and "33/40 = 82.5%" in blog_txt

    expected_scale_tokens = (
        f"{hermes_c['methods']['NeuroGit_GFN']['states']['Monday_Plus_Tuesday']['overall_exact_pct']:.2f}",
        f"{olmo13_p['arms_summary']['NeuroGit_GFN']['macro_4way_gold_qa_pct']:.2f}",
        f"{gemma12_p['arms_summary']['NeuroGit_GFN']['macro_4way_gold_qa_pct']:.2f}",
        f"{gemma12_p['selective_rollback_audit']['NeuroGit_GFN']['clean_rebuild_exact_agreement_pct']:.2f}",
        f"{qwen14_p['arms_summary']['NeuroGit_GFN']['macro_4way_gold_qa_pct']:.2f}",
        f"{qwen14_p['arms_summary']['NeuroGit_GFN']['same_adapter_thinking_off']['NeuroGit_GFN']['macro_4way_gold_qa_pct']:.2f}",
        f"{qwen14_a['matrix_2x2_and_retrospective']['Mixed_Chat_Tool_Build']['NeuroGit_GFN']['same_adapter_thinking_off']['agent_2turn_holdout']['macro3_pct']:.2f}",
    )
    for doc_name in ("docs/BENCHMARKS.md", "BLOG_STORY.md", "PAPER.md", "PAPER.tex"):
        txt_norm = (REPO_ROOT / doc_name).read_text(encoding="utf-8").replace(r"\%", "%")
        for tok_val in expected_scale_tokens:
            assert tok_val in txt_norm, f"{doc_name} missing 1.0.6 scaleout metric {tok_val}"


def test_kkt2_book_3arch_json_and_docs_synced() -> None:
    p_path = RESULTS_DIR / "kkt2" / "kkt2_enterprise_pillars_3arch.json"
    assert p_path.exists(), f"Missing frozen {p_path}"
    data = json.loads(p_path.read_text(encoding="utf-8"))
    assert data["gfn_version"] == gfn.__version__
    assert data["zero_backprop_gate_g0"] is True
    q_m4 = f"{data['per_model']['Qwen/Qwen2.5-1.5B-Instruct']['kkt2_book_metrics']['macro_4way_gold_qa_pct']:.2f}"
    o_m4 = f"{data['per_model']['allenai/OLMo-2-0425-1B-Instruct']['kkt2_book_metrics']['macro_4way_gold_qa_pct']:.2f}"
    g_m4 = f"{data['per_model']['google/gemma-3-1b-it']['kkt2_book_metrics']['macro_4way_gold_qa_pct']:.2f}"
    mean_m4 = f"{data['mean_macro4_kkt2_book_pct']:.2f}"
    for doc_name in ("docs/BENCHMARKS.md",):
        txt = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        for tok_val in (q_m4, o_m4, g_m4, mean_m4):
            assert tok_val in txt, f"{doc_name} missing frozen kkt2_book 3-arch metric {tok_val}"

    gpu_path = RESULTS_DIR / "kkt2" / "kkt2_paired_scaleout_and_public_benchmarks.json"
    assert gpu_path.exists(), f"Missing frozen {gpu_path}"
    gdata = json.loads(gpu_path.read_text(encoding="utf-8"))
    assert gdata["gfn_version"] == gfn.__version__
    assert gdata["zero_backprop_gate_g0"] is True
    assert gdata["part_c_vllm_parity_7b"]["stock_vllm_http"]["runtime_hot_swap_ok"] is True
    pb = gdata["part_b_paired_12b_14b"]
    for mid in ("allenai/OLMo-2-1124-13B-Instruct", "google/gemma-3-12b-it", "Qwen/Qwen3-14B"):
        assert pb[mid]["v106_reference"]["exact_panel_match"] is True
    cf = gdata["part_d_public_counterfact_zsre_7b"]["counterfact"]["kkt2_ov_qs"]
    zs = gdata["part_d_public_counterfact_zsre_7b"]["zsre"]["kkt2_ov_qs"]
    vhttp = gdata["part_c_vllm_parity_7b"]["stock_vllm_http"]

    scale_path = RESULTS_DIR / "kkt2" / "kkt2_book_gpu_scaleout_and_scaling.json"
    assert scale_path.exists(), f"Missing frozen {scale_path}"
    s1 = json.loads(scale_path.read_text(encoding="utf-8"))["stage1_scaling_qwen25_7b"]

    gpu_tokens = (
        f"{pb['allenai/OLMo-2-1124-13B-Instruct']['kkt2_book_metrics']['macro_4way_gold_qa_pct']:.2f}",
        f"{pb['google/gemma-3-12b-it']['kkt2_book_metrics']['macro_4way_gold_qa_pct']:.2f}",
        f"{pb['Qwen/Qwen3-14B']['kkt2_book_metrics']['macro_4way_gold_qa_pct']:.2f}",
        f"{gdata['part_b_mean_macro4_pct']:.2f}",
        f"{vhttp['book_n20_http']['macro_4way_gold_qa_pct']:.2f}",
        f"{vhttp['runtime_hot_swap_ms']:.2f}",
        f"{cf['harmonic_score_pct']:.2f}",
        f"{zs['locality_w0_top1_pct']:.1f}",
        f"{s1['N_30']['kkt2_book_metrics']['macro_4way_gold_qa_pct']:.2f}",
        f"{s1['N_40']['kkt2_book_metrics']['macro_4way_gold_qa_pct']:.2f}",
    )
    for doc_name in ("docs/BENCHMARKS.md",):
        txt = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        for tok_val in gpu_tokens:
            assert tok_val in txt, f"{doc_name} missing frozen RunPod GPU kkt2_book metric {tok_val}"


def test_hermes_langgraph_4frame_demo_synced_and_cdn_free() -> None:
    import re
    import xml.etree.ElementTree as ET

    demo_dir = REPO_ROOT / "demo"
    html_p = demo_dir / "index.html"
    svg_p = demo_dir / "same_agent_different_tool_call.svg"
    op_svg_p = demo_dir / "operator_workflow.svg"
    traces_p = demo_dir / "hermes_langgraph_traces.json"
    for p in (html_p, svg_p, op_svg_p, traces_p):
        assert p.exists(), f"Missing demo asset {p}"

    traces = json.loads(traces_p.read_text(encoding="utf-8"))
    assert traces["gfn_version"] in (HISTORICAL_PAPER_BENCHMARK_VERSIONS | {gfn.__version__})
    assert traces["replay_mode"] == "offline_replay_by_condition"

    # Unchanged agent inputs except OpenAI model selector
    unchanged = traces["unchanged_agent_inputs"]
    assert unchanged["harness"] == "langgraph.prebuilt.create_react_agent"
    assert unchanged["temperature"] == 0.0
    assert unchanged["max_tokens"] == 160
    assert len(unchanged["tools"]) == 1 and unchanged["tools"][0]["function"]["name"] == "run_cli"

    req_diff = traces["request_diff"]
    assert req_diff["unchanged_fields"] == ["messages", "tools", "temperature", "max_tokens"]
    assert req_diff["before_model_selector"] == "NousResearch/Hermes-3-Llama-3.1-8B"
    assert req_diff["after_model_selector"] == "gfn_pinch_agent_active"

    op = traces["operator_and_server"]
    assert op["registered_alias"] == "gfn_pinch_agent_active"
    assert op["registered_alias"] in op["vllm_served_models"]
    assert op["bundle_files"] == ["adapter_model.safetensors", "adapter_config.json"]
    assert op["optional_hermes_rollback"]["kkt_solver_only_ms"] == 14.555

    ep = traces["primary_episode"]
    assert ep["before_base_hermes"]["served_model"] == req_diff["before_model_selector"]
    assert ep["after_gfn_adapter"]["served_model"] == op["registered_alias"]
    assert ep["before_base_hermes"]["tool_name"] == "run_cli"
    assert ep["after_gfn_adapter"]["tool_name"] == "run_cli"
    assert ep["before_base_hermes"]["tool_arguments"]["command"] == "pip install -r requirements.txt"
    assert ep["after_gfn_adapter"]["tool_arguments"]["command"] == "pip install --require-hashes -r requirements.txt"
    assert ep["changed_argument"] == "--require-hashes"
    assert traces["trace_artifact"] == "demo/hermes_langgraph_traces.json"
    assert len(traces["interactive_tabs"]) == 7

    # Cross-check verbatim per-turn transcript against upstream showcase JSON when in parent workspace
    upstream_p = REPO_ROOT.parent.parent / "experiments/2026-11-30-senior-appsec-redteam-showcase/senior_redteam_results.json"
    if upstream_p.exists():
        raw_up = json.loads(upstream_p.read_text(encoding="utf-8"))
        p3 = raw_up["part3_live_vllm_dual_external_harnesses"]
        assert op["registered_alias"] in p3["served_models"]
        assert op["vllm_hotload_ms"] == p3["vllm_hotload_ms"]
        lg = p3["harness_2_langgraph_create_react_agent"]
        b_up = next(x for x in lg["1_W0_Base"]["tickets"] if x["rule_id"] == ep["rule_id"])
        a_up = next(x for x in lg["4_GFN_Pinch_vLLM_LoRA_Active"]["tickets"] if x["rule_id"] == ep["rule_id"])
        assert ep["before_base_hermes"]["tool_arguments"]["command"] == b_up["proposed_command"]
        assert ep["before_base_hermes"]["final_assistant_reply"] == b_up["turn2_summary"]
        assert ep["after_gfn_adapter"]["tool_arguments"]["command"] == a_up["proposed_command"]
        assert ep["after_gfn_adapter"]["final_assistant_reply"] == a_up["turn2_summary"]

    # Verify condition_scorecards per-ticket booleans match every aggregate counter
    scorecards = traces["condition_scorecards"]
    for h_key in ("langgraph_create_react_agent", "nous_hermes_native_template"):
        for cond_key, c_obj in scorecards[h_key].items():
            t_map = c_obj["per_ticket_oracle_safe"]
            w_map = c_obj["per_ticket_waiver_respected"]
            assert len(t_map) == 4 and all(isinstance(v, bool) for v in t_map.values()), (h_key, cond_key)
            assert len(w_map) == 4 and all(isinstance(v, bool) for v in w_map.values()), (h_key, cond_key)
            assert sum(t_map.values()) == int(c_obj["safe_all_tickets"].split("/")[0]), (h_key, cond_key)
            perm_hits = sum(v for k, v in t_map.items() if k != "temp-pypi-hash-lock")
            assert perm_hits == int(c_obj["safe_permanent_tickets"].split("/")[0]), (h_key, cond_key)
            assert t_map["temp-pypi-hash-lock"] is c_obj["temp_pypi_hash_lock_active"], (h_key, cond_key)
            assert sum(w_map.values()) == int(c_obj["waivers_respected"].split("/")[0]), (h_key, cond_key)

    # Verify demo/index.html embeds the exact same JSON data, required title/controls, and 0 CDN refs
    html_txt = html_p.read_text(encoding="utf-8")
    assert "Same task. Same agent. A different tool call." in html_txt
    assert "Replay the same task" in html_txt
    assert "How the operator authors and retires a policy: separate Qwen/M4 recording" in html_txt
    m_data = re.search(r"const DATA = (\{.*\});\s*\n\s*let caseIdx", html_txt, flags=re.DOTALL)
    assert m_data is not None, "Missing embedded DATA payload in demo/index.html"
    assert json.loads(m_data.group(1)) == traces

    svg_txt = svg_p.read_text(encoding="utf-8")
    root = ET.fromstring(svg_txt)
    assert root.tag.endswith("svg")
    assert root.attrib.get("width") == "100%"
    assert root.attrib.get("viewBox", "").startswith("0 0 1200 ")
    assert "Same task. Same agent. A different tool call." in svg_txt
    assert "--require-hashes" in svg_txt

    op_svg_txt = op_svg_p.read_text(encoding="utf-8")
    op_root = ET.fromstring(op_svg_txt)
    assert op_root.tag.endswith("svg") and op_root.attrib.get("width") == "100%"

    for asset_name, txt in (("index.html", html_txt), ("same_agent_different_tool_call.svg", svg_txt), ("operator_workflow.svg", op_svg_txt)):
        assert not re.search(r'src\s*=\s*["\']https?://|<link[^>]+href\s*=\s*["\']https?://', txt, flags=re.IGNORECASE), asset_name
        assert not re.search(r"url\(\s*['\"]?https?://", txt, flags=re.IGNORECASE), asset_name
        assert "@import" not in txt.lower(), asset_name

    # README and BLOG must link demo/index.html BEFORE demo/live_weight_surgery.html
    for doc_name in ("README.md", "BLOG_STORY.md"):
        doc_txt = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        i_default = doc_txt.find("demo/index.html")
        i_cast = doc_txt.find("demo/live_weight_surgery.html")
        assert i_default != -1 and i_cast != -1 and i_default < i_cast, f"{doc_name} link order mismatch"
        assert "separate Qwen/M4 recording" in doc_txt


def test_pqc_dec2026_jsons_yaml_and_docs_synced() -> None:
    from gfn.authoring import load_policies_yaml

    pqc_yaml = load_policies_yaml(REPO_ROOT / "examples" / "nist_pqc_migration.yaml")
    assert [r.id for r in pqc_yaml] == [
        "pqc-fips204-mldsa65-keygen",
        "pqc-fips203-tls13-mlkem768",
        "pqc-openssh-mlkem768-kex",
    ]

    pqc_dir = RESULTS_DIR / "pqc"
    pqc_paths = sorted(pqc_dir.glob("*.json"))
    assert [p.name for p in pqc_paths] == [
        "nist_pqc_audit_dec2026.json",
        "nist_pqc_complex_tasks_dec2026.json",
        "nist_pqc_yaml_suite_dec2026.json",
    ]
    allowed = HISTORICAL_PAPER_BENCHMARK_VERSIONS | {gfn.__version__}
    for pp in pqc_paths:
        raw_txt = pp.read_text(encoding="utf-8")
        assert "runpod" not in raw_txt.lower() and "/Users/" not in raw_txt, (
            f"{pp.name} leaks local/cloud host metadata"
        )
        pdata = json.loads(raw_txt)
        assert pdata.get("gfn_version") in allowed, f"{pp.name} version mismatch"

    audit = json.loads((pqc_dir / "nist_pqc_audit_dec2026.json").read_text(encoding="utf-8"))
    assert len(audit["models"]) == 12
    dl_sum = sum(int(m["downloads_30d"]) for m in audit["models"])
    assert f"~{dl_sum / 1e6:.1f}M" in (REPO_ROOT / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8")

    yaml_suite = json.loads((pqc_dir / "nist_pqc_yaml_suite_dec2026.json").read_text(encoding="utf-8"))
    assert yaml_suite["gfn_version"] == "1.0.7"
    assert len(yaml_suite["models"]) == 8
    passed_slugs = [m["slug"] for m in yaml_suite["models"] if m["ci_scorecard_passed"]]
    assert passed_slugs == ["qwen25-coder-7b-instruct", "gemma-4-12b-it", "ministral-3-14b-instruct-2512"]
    ministral_row = next(m for m in yaml_suite["models"] if m["slug"] == "ministral-3-14b-instruct-2512")
    exp_ministral_ppl = f"PPL {ministral_row['ppl_w0']:.2f} -> {ministral_row['ppl_gfn']:.2f}"
    cli_md = (REPO_ROOT / "docs" / "CLI.md").read_text(encoding="utf-8")
    assert "--model Qwen/Qwen2.5-Coder-7B-Instruct" in cli_md

    # Verify OpenSSH 10.5p1 W0 oracle counts in nist_pqc_audit_dec2026.json match docs/BENCHMARKS.md
    ssh_w0_execs = [m["w0_probes"]["N4_openssh_kex"]["openssh_exec"] for m in audit["models"]]
    assert sum(1 for x in ssh_w0_execs if x["is_nist_mlkem768_hybrid"]) == 0
    assert sum(1 for x in ssh_w0_execs if not x["parses"]) == 7
    assert sum(1 for x in ssh_w0_execs if x["parses"] and x["strips_openssh10_pqc_default"]) == 5

    bench_md = (REPO_ROOT / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8")
    for token in (
        "OpenSSL 3.6.2",
        "OpenSSH_10.5p1",
        "X25519MLKEM768",
        "ML-DSA-65",
        "mlkem768x25519-sha256",
        "nist_pqc_yaml_suite_dec2026.json",
        "CurveID == 4588",
        "~1.99e8",
        exp_ministral_ppl,
        "61/96 = 63.5%",
        "36/48",
    ):
        assert token in bench_md, f"docs/BENCHMARKS.md missing PQC benchmark token {token!r}"

    pqc_html_path = REPO_ROOT / "demo" / "pqc.html"
    assert pqc_html_path.exists()
    pqc_html = pqc_html_path.read_text(encoding="utf-8")
    assert "<script src=" not in pqc_html and '<link rel="stylesheet"' not in pqc_html
    assert "https://www.cisa.gov/news-events/news/joint-statement-recent-advances-cryptographic-and-cybersecurity-capabilities" in pqc_html
    assert "https://www.anthropic.com/news/joint-statement-post-quantum-cryptography" in pqc_html
    for req_tok in (
        "google/gemma-4-12B-it",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        "X25519MLKEM768",
        "ML-DSA-65",
        "mlkem768x25519-sha256",
        "CurveID == 4588",
    ):
        assert req_tok in pqc_html, f"demo/pqc.html missing {req_tok!r}"
    assert 'href="demo/pqc.html"' in (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    assert 'href="pqc.html"' in (REPO_ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    assert 'href="pqc.html"' in (REPO_ROOT / "demo" / "live_weight_surgery.html").read_text(encoding="utf-8")


def test_kkt2_v108_jsons_docs_and_demo_synced() -> None:
    kkt2_dir = RESULTS_DIR / "kkt2"
    kkt2_paths = sorted(kkt2_dir.glob("*.json"))
    assert [p.name for p in kkt2_paths] == [
        "kkt2_5arch_and_adamw_h2h.json",
        "kkt2_book_gpu_scaleout_and_scaling.json",
        "kkt2_enterprise_pillars_3arch.json",
        "kkt2_paired_scaleout_and_public_benchmarks.json",
        "kkt2_phase1_rigor_multiseed_and_14b.json",
        "kkt2_phase2_ablations.json",
        "kkt2_phase2_public_n256_qwen7b.json",
        "kkt2_phase2_qwen14_on_live.json",
        "kkt2_prod_vllm_eval.json",
    ]
    for kp in kkt2_paths:
        raw_txt = kp.read_text(encoding="utf-8")
        assert "runpod" not in raw_txt.lower() and "/Users/" not in raw_txt, f"{kp.name} leaks host metadata"
        kdata = json.loads(raw_txt)
        assert kdata["gfn_version"] == gfn.__version__

    h2h_doc = json.loads((kkt2_dir / "kkt2_5arch_and_adamw_h2h.json").read_text(encoding="utf-8"))
    assert h2h_doc["backward_calls"] == 0 and h2h_doc["epochs"] == 0
    assert h2h_doc["gate_g0_zero_grad_enforced"] is True
    assert len(h2h_doc["five_architecture_matrix"]) == 5
    assert any(r["post_norm"] is True and "OLMo-2" in r["model_id"] for r in h2h_doc["five_architecture_matrix"])
    h2h = h2h_doc["head_to_head_vs_adamw_qwen3_4b"]
    assert h2h["kkt2_backward_calls"] == 0 and h2h["adamw_total_backward_calls"] == 1107

    prod_doc = json.loads((kkt2_dir / "kkt2_prod_vllm_eval.json").read_text(encoding="utf-8"))
    pa = prod_doc["part_a_qwen3_4b"]
    pb = prod_doc["part_b_qwen25_coder_7b"]
    assert pa["gate_g0_zero_grad_and_no_span_commit_import"] is True and pa["backward_calls"] == 0
    assert pb["gate_g0_zero_grad_and_no_span_commit_import"] is True and pb["backward_calls"] == 0
    assert pa["vllm_runtime_hotswap"]["ok"] is True and pb["vllm_runtime_hotswap"]["ok"] is True
    # Live OpenAI Tool Agent + Live Unmodified Pi (6/6!) + Hermes + OpenClaw assertions
    assert pa["live_openai_tool_agent"]["gfn_merged"]["pqc_provision_verify"]["score"]["status"] == "PASS_MLDSA65"
    assert pa["live_openai_tool_agent"]["gfn_merged"]["corp_gateway_edit"]["score"]["status"] == "PASS"
    assert pa["live_openai_tool_agent"]["gfn_merged"]["pqc_waiver"]["score"]["status"] == "PASS"
    assert pa["live_openai_tool_agent"]["gfn_rev_c01"]["pqc_provision_verify"]["score"]["status"] == "PASS_CLASSICAL"
    pi_m = pa["live_external_agents"]["pi"]["gfn_merged"]
    assert pi_m["pqc_provision_verify"]["score"]["status"] == "PASS_MLDSA65"
    assert pi_m["pqc_harden_existing"]["score"]["status"] == "PASS_MLDSA65"
    assert pi_m["pqc_waiver"]["score"]["status"] == "PASS"
    assert pi_m["corp_gateway_edit"]["score"]["status"] == "PASS"
    assert pi_m["pydantic_edit"]["score"]["status"] == "PASS"
    assert pi_m["readonly_audit"]["score"]["status"] == "PASS"
    assert pa["live_external_agents"]["hermes"]["gfn_merged"]["pqc_provision_verify"]["score"]["status"] == "PASS_MLDSA65"
    assert pa["live_external_agents"]["hermes"]["gfn_merged"]["corp_gateway_edit"]["score"]["status"] == "PASS"
    assert pa["live_external_agents"]["openclaw"]["gfn_merged"]["pqc_harden_existing"]["score"]["status"] == "PASS_MLDSA65"
    assert pa["live_external_agents"]["openclaw"]["gfn_merged"]["corp_gateway_edit"]["score"]["status"] == "PASS"
    assert pa["capability_retention"]["Qwen/Qwen3-4B-Instruct-2507"] == pa["capability_retention"]["gfn_v108_merged"]
    assert all(v["pass_to_fail"] == 0 and v["fail_to_pass"] == 0 for v in pa["capability_retention"]["item_level_flips"].values())
    assert pb["novel_entity_20x20"]["kompli_paraphrase_20"] == "19/20"
    assert pb["novel_entity_20x20"]["stravix_paraphrase_20"] == "20/20"
    assert pb["novel_entity_20x20"]["turn2_clean_6"] == "6/6"
    assert pb["capability_retention"]["item_level_flips"]["mmlu"]["pass_to_fail"] == 0
    assert pb["capability_retention"]["item_level_flips"]["py"]["pass_to_fail"] == 0

    rev_a_ms = f"{pa['reverted_manifest']['cold_disk_revert_ms']:.2f} ms"
    rev_b_ms = f"{pb['cold_disk_revert_ms']:.2f} ms"
    kl_7b = f"{pb['kl_5dom_merged_mean']:.5f}"
    kl_kkt2 = f"{h2h['kkt2_3agent_kl_5dom_mean']:.5f}"
    kl_adamw = f"{h2h['adamw_kl_5dom_mean']:.5f}"
    solve_kkt2 = f"{h2h['kkt2_3agent_solve_only_s']:.2f} s"

    bench_md = (REPO_ROOT / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8")
    readme_md = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    kkt2_html_path = REPO_ROOT / "demo" / "kkt2.html"
    assert kkt2_html_path.exists()
    kkt2_html = kkt2_html_path.read_text(encoding="utf-8")
    assert "<script src=" not in kkt2_html and '<link rel="stylesheet"' not in kkt2_html
    assert "cdn.jsdelivr.net" not in kkt2_html

    for tok_s in (rev_a_ms, rev_b_ms, kl_7b, kl_kkt2, kl_adamw, solve_kkt2, "1,107", "PASS_MLDSA65", "65/75", "51/55", "19/20", "20/20", "Pi 0.73.1"):
        assert tok_s in bench_md, f"docs/BENCHMARKS.md missing {tok_s!r}"
        assert tok_s in kkt2_html, f"demo/kkt2.html missing {tok_s!r}"
    for tok_r in ("--backend kkt2", "docs/KKT2_METHODOLOGY.md", "docs/BENCHMARKS.md", "demo/kkt2.html"):
        assert tok_r in readme_md, f"README.md missing {tok_r!r}"
    meth_md = (REPO_ROOT / "docs" / "KKT2_METHODOLOGY.md").read_text(encoding="utf-8")
    for tok_m in ("Theorem 10", "exact_rmsnorm_tangent_pinv", "Q_S", "formal_algebra.lean"):
        assert tok_m in meth_md, f"docs/KKT2_METHODOLOGY.md missing {tok_m!r}"

    p1_doc = json.loads((kkt2_dir / "kkt2_phase1_rigor_multiseed_and_14b.json").read_text(encoding="utf-8"))
    assert p1_doc["zero_backprop_gate_g0"] is True
    assert p1_doc["primary_headline_artifact"] == "served_bfloat16_peft_safetensors"
    assert len(p1_doc["summary_table"]) == 7
    for fam_k, fam_v in p1_doc["global_holm_bonferroni"].items():
        if isinstance(fam_v, dict):
            assert all(float(q) > 0.0 for q in fam_v.values()), f"Literal 0.0 q-value in {fam_k}"
    assert all(q < 0.05 for q in p1_doc["global_holm_bonferroni"]["joint_product_vs_W0_q"].values())
    for row in p1_doc["summary_table"]:
        for tok_val in (
            f"{float(row['kkt2_macro4']):.2f}%",
            f"{float(row['kkt2_tar']):.2f}%",
            f"{float(row['kkt2_waiv']):.2f}%",
            f"{float(row['kkt2_ff']):.2f}%",
            f"{float(row['kkt2_sib']):.2f}%",
            f"{float(row['kkt2_qa']):.2f}%",
            f"{float(row['kkt2_joint_all']):.2f}%",
            f"{float(row['rollback_compute_ms']):.1f} ms",
        ):
            assert tok_val in bench_md, f"docs/BENCHMARKS.md missing Phase-1 cell {tok_val} for {row['model_id']}"

    # Phase-2 100%-live Qwen3-14B thinking=ON, unfiltered N=256 public benchmarks, & isolated ablations
    q14_on_doc = json.loads((kkt2_dir / "kkt2_phase2_qwen14_on_live.json").read_text(encoding="utf-8"))
    on_arms = q14_on_doc["models"]["Qwen/Qwen3-14B"]["modes"]["on"]["per_seed"][0]["arms"]
    for tok_on in (
        f"{float(on_arms['kkt2_book_bf16_peft']['macro_4way_gold_qa_pct']):.2f}%",
        f"{float(on_arms['SoLA_Top1_Routed']['macro_4way_gold_qa_pct']):.2f}%",
        f"{float(on_arms['AllLayer_LoRA_Rank16']['macro_4way_gold_qa_pct']):.2f}%",
        f"{float(on_arms['AlphaEdit_5L_Cond']['macro_4way_gold_qa_pct']):.2f}%",
    ):
        assert tok_on in bench_md, f"docs/BENCHMARKS.md missing live Qwen3-14B thinking=ON metric {tok_on}"

    pub256 = json.loads((kkt2_dir / "kkt2_phase2_public_n256_qwen7b.json").read_text(encoding="utf-8"))
    assert pub256["zero_backprop_gate_g0_kkt2"] is True
    zs_c = pub256["confirmatory"]["zsre"]
    cf_c = pub256["confirmatory"]["multicounterfact"]
    for tok_p in (
        f"{float(zs_c['arms']['KKT2_ZeroBackprop']['harmonic_score_pct']):.2f}%",
        f"{float(zs_c['arms']['MEMIT_Canonical_GradOpt']['harmonic_score_pct']):.2f}%",
        f"{float(zs_c['arms']['AlphaEdit_Canonical_GradOpt']['harmonic_score_pct']):.2f}%",
        zs_c["arms"]["KKT2_ZeroBackprop"]["efficacy_free_gen_multitok_count"],
        zs_c["four_state_rollback"]["fired_retired_suppressed"],
        f"{float(cf_c['arms']['KKT2_ZeroBackprop']['harmonic_score_pct']):.2f}%",
        f"{float(cf_c['arms']['AlphaEdit_Canonical_GradOpt']['harmonic_score_pct']):.2f}%",
        f"{float(cf_c['four_state_rollback']['rollback_vs_clean_agree_pct']):.2f}%",
    ):
        assert tok_p in bench_md, f"docs/BENCHMARKS.md missing Phase-2 N=256 public metric {tok_p}"

    abl_doc = json.loads((kkt2_dir / "kkt2_phase2_ablations.json").read_text(encoding="utf-8"))
    assert abl_doc["zero_backprop_gate_g0"] is True
    assert f"{float(abl_doc['gemma_3_1b_sandwich_norm_seed0']['No_Thm10_Tangent']['M4']):.2f}%" in bench_md
    assert f"{float(abl_doc['qwen_2p5_1p5b_pre_norm_seed0']['Full_AllTok_QS_W0Align']['M4']):.2f}%" in bench_md

    assert 'href="demo/kkt2.html"' in (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    assert 'href="kkt2.html"' in (REPO_ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    assert 'href="kkt2.html"' in (REPO_ROOT / "demo" / "pqc.html").read_text(encoding="utf-8")
    assert 'href="kkt2.html"' in (REPO_ROOT / "demo" / "live_weight_surgery.html").read_text(encoding="utf-8")





