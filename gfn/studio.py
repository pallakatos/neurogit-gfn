"""NeuroGit-GFN Command-Line Interface & Interactive Weight Surgery Studio (`gfn.studio`)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

from gfn import __version__
from gfn.authoring import (
    PolicyReceipt,
    compile_policy_book,
    compile_span_policy_book,
    load_policies_yaml,
    parse_pinch_command,
    propose_pinch,
    save_policies_yaml,
)
from gfn.block_ledger import BlockLedger
from gfn.bundle import GFNBundle, export_merged_model_dir
from gfn.compiler import CompilerConfig, PolicySpec, compile_policies
from gfn.fingerprint import (
    BaseCheckpointDriftError,
    compute_base_checkpoint,
    detect_bundle_format,
    read_bundle_base_checkpoint,
    resolve_checkpoint_dir,
    verify_base_checkpoint,
)
from gfn.harness import (
    DirectChatHarness,
    batched_greedy_generate,
    discover_backbone,
    load_causal_lm,
    strip_special_suffix,
)
from gfn.span_commit import SpanCompileConfig


def _verify_loaded_base(
    expected_bc: dict[str, Any] | None,
    *,
    model: Any,
    tok: Any,
    model_id: str,
    mode: str,
    allow_drift: bool,
    strict_legacy: bool = False,
) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    """Verify loaded model against `expected_bc`. Returns `(ver_report, drift_overridden, actual_bc)`."""
    actual_bc = compute_base_checkpoint(model=model, tokenizer=tok, model_id=model_id, mode=mode)
    try:
        rep = verify_base_checkpoint(expected_bc, actual_bc, mode=mode, strict_legacy=strict_legacy)
        if rep.get("status") == "unverified_legacy":
            print(f"[WARN] {rep['warning']}", file=sys.stderr)
        return rep, False, actual_bc
    except BaseCheckpointDriftError as exc:
        if not allow_drift:
            raise
        print(f"[WARN] --allow-base-drift active: {exc}", file=sys.stderr)
        return (
            {
                "status": "drift_overridden",
                "verified": False,
                "verification_mode": mode,
                "mismatched_components": exc.mismatched_components,
            },
            True,
            actual_bc,
        )


def _cmd_compile(args: argparse.Namespace) -> int:
    pol_path = Path(args.policies)
    backend = str(getattr(args, "backend", "span") or "span")
    if args.verify and pol_path.suffix.lower() not in (".yaml", ".yml"):
        print(
            json.dumps(
                {
                    "status": "unsupported_verify_format",
                    "passed": False,
                    "error": "--verify requires a declarative policies.yaml file.",
                },
                indent=2,
            )
        )
        return 2
    if backend == "span" and pol_path.suffix.lower() not in (".yaml", ".yml"):
        print(
            json.dumps(
                {
                    "status": "unsupported_input_format",
                    "passed": False,
                    "error": "Raw JSON PolicySpec files require `--backend kkt`; `--backend span` expects policies.yaml.",
                },
                indent=2,
            )
        )
        return 2

    model, tok, dev = load_causal_lm(args.model, dtype=torch.bfloat16, local_only=args.local_only)

    if pol_path.suffix.lower() in (".yaml", ".yml"):
        receipts = load_policies_yaml(pol_path)
        if backend == "span":
            span_cfg = SpanCompileConfig(
                rank=int(getattr(args, "rank", 4)),
                epochs=int(getattr(args, "epochs", 9)),
                serving_dtype="bfloat16",
                strict_admission=bool(args.verify),
            )
            scorecard = compile_span_policy_book(
                model,
                tok,
                receipts,
                out_dir=Path(args.out_dir),
                model_id=args.model,
                dtype=torch.bfloat16,
                policies_yaml_path=pol_path,
                strict_verify=bool(args.verify),
                cfg=span_cfg,
            )
            print(json.dumps(scorecard, indent=2))
            return 0 if scorecard.get("passed", False) else 2

        harness = DirectChatHarness(tok, model, args.model)
        scorecard = compile_policy_book(
            model,
            tok,
            harness,
            receipts,
            out_dir=Path(args.out_dir),
            dev=dev,
            dtype=torch.bfloat16,
            policies_yaml_path=pol_path,
            strict_verify=bool(args.verify),
            cfg=CompilerConfig(),
        )
        print(json.dumps(scorecard, indent=2))
        return 0 if scorecard.get("passed", False) else 2

    harness = DirectChatHarness(tok, model, args.model)
    spec_data = json.loads(pol_path.read_text(encoding="utf-8"))
    policies = [PolicySpec(**row) for row in spec_data]
    bundle, meta = compile_policies(model, tok, harness, policies, dev, cfg=CompilerConfig())
    bundle.base_checkpoint = compute_base_checkpoint(model=model, tokenizer=tok, model_id=args.model, mode="full")
    bytes_rep = bundle.save(Path(args.out_dir))
    print(json.dumps({"status": "compiled", "backend": "kkt", "out_dir": str(args.out_dir), "meta": meta, "bytes": bytes_rep}, indent=2))
    return 0


def _cmd_check_base(args: argparse.Namespace) -> int:
    """CPU-only zero-GPU base-checkpoint preflight (`gfn check-base`)."""
    bdir = Path(args.bundle_dir)
    try:
        fmt, expected_bc, manifest = read_bundle_base_checkpoint(bdir)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        return 2

    model_ref = args.model or str(
        (expected_bc or {}).get("model_id")
        or manifest.get("model_id")
        or (manifest.get("base_fingerprint") or {}).get("model_id")
        or ""
    )
    if not model_ref:
        print(json.dumps({"status": "error", "error": "Provide --model <path_or_repo_id> to verify against."}, indent=2))
        return 2

    ckpt_dir = resolve_checkpoint_dir(model_ref, local_only=bool(args.local_only))
    if ckpt_dir is None:
        print(
            json.dumps(
                {
                    "status": "error",
                    "error": f"Could not resolve local or cached checkpoint directory for {model_ref!r} without loading weights.",
                },
                indent=2,
            )
        )
        return 2

    mode = "probe" if bool(args.quick) else "full"
    try:
        actual_bc = compute_base_checkpoint(model_dir=ckpt_dir, model_id=model_ref, mode=mode)
        ver = verify_base_checkpoint(expected_bc, actual_bc, mode=mode, strict_legacy=bool(args.strict))
    except BaseCheckpointDriftError as exc:
        print(
            json.dumps(
                {
                    "status": "drift_detected",
                    "verified": False,
                    "bundle_format": fmt,
                    "verification_mode": mode,
                    "mismatched_components": exc.mismatched_components,
                    "error": str(exc),
                },
                indent=2,
            )
        )
        return 2

    print(
        json.dumps(
            {
                **ver,
                "bundle_format": fmt,
                "checkpoint_dir": str(ckpt_dir),
                "base_checkpoint": actual_bc,
            },
            indent=2,
        )
    )
    return 0


def _cmd_rebase(args: argparse.Namespace) -> int:
    """Replay active non-retired policies from an existing bundle cleanly onto a new `--onto` base checkpoint."""
    bdir = Path(args.bundle_dir)
    odir = Path(args.out_dir)
    bdir_r = bdir.resolve()
    odir_r = odir.resolve()
    if odir_r == bdir_r or odir_r.is_relative_to(bdir_r) or bdir_r.is_relative_to(odir_r):
        print(
            json.dumps(
                {
                    "status": "error",
                    "error": "Refusing overlapping or in-place rebase: --out-dir must not equal or overlap --bundle-dir.",
                },
                indent=2,
            )
        )
        return 2

    try:
        fmt, _expected_bc, manifest = read_bundle_base_checkpoint(bdir)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        return 2

    pol_path = Path(args.policies) if args.policies else (bdir / "policies.yaml")
    if not pol_path.exists():
        print(
            json.dumps(
                {
                    "status": "error",
                    "error": f"No bundled policies.yaml in {bdir}; pass `--policies path/to/policies.yaml` for legacy bundles.",
                },
                indent=2,
            )
        )
        return 2

    retired_ids: set[str]
    if fmt == "v2_span":
        retired_ids = {str(x) for x in manifest.get("retired_policy_ids", [])}
        default_backend = "span"
    else:
        retired_ids = {str(x) for x in manifest.get("tombstoned_rule_ids", [])}
        default_backend = "kkt"

    backend = default_backend if args.backend == "auto" else str(args.backend)
    all_receipts = load_policies_yaml(pol_path)
    active_receipts = [r for r in all_receipts if r.id not in retired_ids]

    model, tok, dev = load_causal_lm(args.onto, dtype=torch.bfloat16, local_only=bool(args.local_only))
    if backend == "span":
        span_cfg = SpanCompileConfig(
            rank=int(getattr(args, "rank", 4)),
            epochs=int(getattr(args, "epochs", 9)),
            serving_dtype="bfloat16",
            strict_admission=bool(args.verify),
        )
        scorecard = compile_span_policy_book(
            model,
            tok,
            active_receipts,
            out_dir=odir,
            model_id=args.onto,
            dtype=torch.bfloat16,
            policies_yaml_path=pol_path,
            strict_verify=bool(args.verify),
            cfg=span_cfg,
            retired_policy_ids=retired_ids,
        )
        scorecard["rebased_from_bundle"] = str(bdir)
        scorecard["excluded_retired_rule_ids"] = sorted(retired_ids)
        print(json.dumps(scorecard, indent=2))
        return 0 if scorecard.get("passed", False) else 2

    harness = DirectChatHarness(tok, model, args.onto)
    scorecard = compile_policy_book(
        model,
        tok,
        harness,
        active_receipts,
        out_dir=odir,
        dev=dev,
        dtype=torch.bfloat16,
        policies_yaml_path=pol_path,
        strict_verify=bool(args.verify),
        cfg=CompilerConfig(),
        tombstoned_rule_ids=retired_ids,
    )
    scorecard["rebased_from_bundle"] = str(bdir)
    scorecard["excluded_retired_rule_ids"] = sorted(retired_ids)
    print(json.dumps(scorecard, indent=2))
    return 0 if scorecard.get("passed", False) else 2


def _cmd_revert(args: argparse.Namespace) -> int:
    bdir = Path(args.bundle_dir)
    out_dir = Path(args.out_dir) if args.out_dir else bdir
    remove_set = set(args.rules)
    try:
        fmt = detect_bundle_format(bdir)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        return 2

    bundled_src_yaml = bdir / "policies.yaml"
    bundled_yaml_receipts = load_policies_yaml(bundled_src_yaml) if bundled_src_yaml.exists() else None

    if fmt == "v2_span":
        ledger = BlockLedger.load(bdir)
        removed_policy_ids: set[str] = set()
        for target in args.rules:
            matched = [c.policy_id for c in ledger.active_commits() if c.commit_id == target or c.policy_id == target]
            try:
                ledger = ledger.revert(target, retire=True)
            except KeyError as exc:
                print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
                return 2
            removed_policy_ids.update(matched)
        man = ledger.export_peft(out_dir, include_objects=True)
        for stale_ver_f in ("bundle.lock.json", "scorecard.json"):
            (out_dir / stale_ver_f).unlink(missing_ok=True)
        if bundled_yaml_receipts is not None:
            kept_b = [r for r in bundled_yaml_receipts if r.id not in (remove_set | removed_policy_ids)]
            save_policies_yaml(out_dir / "policies.yaml", kept_b)
        if args.policies:
            p_yaml = Path(args.policies)
            if p_yaml.exists():
                kept = [r for r in load_policies_yaml(p_yaml) if r.id not in (remove_set | removed_policy_ids)]
                save_policies_yaml(p_yaml, kept)
        print(
            json.dumps(
                {
                    "status": "reverted",
                    "backend": "span",
                    "out_dir": str(out_dir),
                    "report": {
                        "active_rule_ids": ledger.active_rule_ids,
                        "retired_policy_ids": sorted(ledger.retired_policy_ids),
                        "total_rank": man["total_rank"],
                        "empty_route_to_base": man["empty_route_to_base"],
                    },
                },
                indent=2,
            )
        )
        return 0

    bundle = GFNBundle.load(bdir)
    try:
        _, rep = bundle.revert_rules(remove_set, persist_dir=out_dir)
    except ValueError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        return 2
    if bundled_yaml_receipts is not None:
        kept_b = [r for r in bundled_yaml_receipts if r.id not in remove_set]
        save_policies_yaml(out_dir / "policies.yaml", kept_b)
    if args.policies:
        p_yaml = Path(args.policies)
        if p_yaml.exists():
            kept = [r for r in load_policies_yaml(p_yaml) if r.id not in remove_set]
            save_policies_yaml(p_yaml, kept)
    print(json.dumps({"status": "reverted", "backend": "kkt", "out_dir": str(out_dir), "report": rep}, indent=2))
    return 0


def _cmd_blame(args: argparse.Namespace) -> int:
    bdir = Path(args.bundle_dir)
    try:
        fmt, expected_bc, manifest = read_bundle_base_checkpoint(bdir)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        return 2

    model_id = str(
        getattr(args, "model", "")
        or (expected_bc or {}).get("model_id")
        or manifest.get("model_id")
        or (manifest.get("base_fingerprint") or {}).get("model_id")
        or ""
    )
    model, tok, dev = load_causal_lm(model_id, dtype=torch.bfloat16, local_only=args.local_only)
    try:
        ver_rep, drift_overridden, _actual_bc = _verify_loaded_base(
            expected_bc,
            model=model,
            tok=tok,
            model_id=model_id,
            mode="probe",
            allow_drift=bool(getattr(args, "allow_base_drift", False)),
            strict_legacy=bool(getattr(args, "strict_base", False)),
        )
    except BaseCheckpointDriftError as exc:
        print(json.dumps({"status": "base_checkpoint_drift", "mismatched_components": exc.mismatched_components, "error": str(exc)}, indent=2))
        return 2

    harness = DirectChatHarness(tok, model, model_id)
    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)

    if fmt == "v2_span":
        ledger = BlockLedger.load(bdir)
        active = ledger.active_commits()
        ed_layers = sorted(active[0].factors.keys()) if active else []
        w0_cpu = {l_i: backbone.get_ffn_proj(layers[l_i]).weight.detach().cpu().clone() for l_i in ed_layers}
        rep = ledger.blame_prompt(model, tok, harness, layers, w0_cpu, args.prompt, dev, torch.bfloat16)
    else:
        bundle = GFNBundle.load(bdir)
        w0_cpu = {l_i: backbone.get_ffn_proj(layers[l_i]).weight.detach().cpu().clone() for l_i in bundle.edited_layers()}
        rep = bundle.blame_prompt(model, tok, harness, layers, w0_cpu, args.prompt, dev, torch.bfloat16)

    rep["base_verification"] = ver_rep["status"]
    rep["base_verified"] = bool(ver_rep["verified"])
    if drift_overridden:
        rep["base_drift_overridden"] = True
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_export_merged(args: argparse.Namespace) -> int:
    bdir = Path(args.bundle_dir)
    try:
        fmt, expected_bc, _manifest = read_bundle_base_checkpoint(bdir)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        return 2

    model, tok, dev = load_causal_lm(args.model, dtype=torch.bfloat16, local_only=args.local_only)
    try:
        ver_rep, drift_overridden, actual_bc = _verify_loaded_base(
            expected_bc,
            model=model,
            tok=tok,
            model_id=args.model,
            mode="full",
            allow_drift=bool(getattr(args, "allow_base_drift", False)),
            strict_legacy=bool(getattr(args, "strict_base", False)),
        )
    except BaseCheckpointDriftError as exc:
        print(json.dumps({"status": "base_checkpoint_drift", "mismatched_components": exc.mismatched_components, "error": str(exc)}, indent=2))
        return 2

    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)
    w0_all = {l_i: backbone.get_ffn_proj(layers[l_i]).weight.detach().cpu().clone() for l_i in range(len(layers))}

    if fmt == "v2_span":
        ledger = BlockLedger.load(bdir)
        prov = ledger.export_merged_model_dir(
            model,
            tok,
            layers,
            w0_all,
            bundle_dir=bdir,
            out_dir=Path(args.out_dir),
            dev=dev,
            dtype=torch.bfloat16,
            base_verification=ver_rep,
            base_drift_overridden=drift_overridden,
            expected_base_checkpoint=expected_bc,
            actual_base_checkpoint=actual_bc,
        )
    else:
        prov = export_merged_model_dir(
            model,
            tok,
            layers,
            w0_all,
            bundle_dir=bdir,
            out_dir=Path(args.out_dir),
            dev=dev,
            dtype=torch.bfloat16,
            base_verification=ver_rep,
            base_drift_overridden=drift_overridden,
            expected_base_checkpoint=expected_bc,
            actual_base_checkpoint=actual_bc,
        )
    print(json.dumps({"status": "exported_merged", "out_dir": str(args.out_dir), "provenance": prov}, indent=2))
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    model, tok, dev = load_causal_lm(args.model, dtype=torch.bfloat16, local_only=args.local_only)
    harness = DirectChatHarness(tok, model, args.model)
    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)
    w0_all = {l_i: backbone.get_ffn_proj(layers[l_i]).weight.detach().cpu().clone() for l_i in range(len(layers))}

    policies_yaml_path = Path(args.policies) if args.policies else None
    receipts: list[PolicyReceipt] = (
        load_policies_yaml(policies_yaml_path) if (policies_yaml_path and policies_yaml_path.exists()) else []
    )
    bundle_dir_work: Path | None = Path(args.bundle_dir) if args.bundle_dir else None
    bundle: GFNBundle | BlockLedger | None = None
    drift_read_only = False
    if bundle_dir_work and ((bundle_dir_work / "gfn_manifest.json").exists() or (bundle_dir_work / "gfn_block_manifest.json").exists()):
        fmt, expected_bc, _man = read_bundle_base_checkpoint(bundle_dir_work)
        ver_mode = "full" if bool(getattr(args, "full_check", False)) else "probe"
        try:
            _ver_rep, drift_read_only, _actual_bc = _verify_loaded_base(
                expected_bc,
                model=model,
                tok=tok,
                model_id=args.model,
                mode=ver_mode,
                allow_drift=bool(getattr(args, "allow_base_drift", False)),
                strict_legacy=bool(getattr(args, "strict_base", False)),
            )
        except BaseCheckpointDriftError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        if fmt == "v2_span":
            bundle = BlockLedger.load(bundle_dir_work)
            bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
        else:
            bundle = GFNBundle.load(bundle_dir_work, expected_model_id=args.model, expected_num_layers=len(layers))
            bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)

    replay_lines: list[str] | None = None
    if args.replay:
        raw_lines = Path(args.replay).read_text(encoding="utf-8").splitlines()
        replay_lines = [ln.strip() for ln in raw_lines if ln.strip() and not ln.strip().startswith("#")]
    replay_idx = 0

    print(f"NeuroGit-GFN Studio | model={args.model} | device={dev}")
    if drift_read_only:
        print(
            "[READ-ONLY BASE-DRIFT INSPECTION MODE] Active bundle was compiled against a different base checkpoint. "
            "/pinch and /revert are disabled; run `gfn rebase --onto <model>` to recompile safely."
        )
    print(
        "Commands: /pinch <old> -> <new>, /pinch apply, /diff [prompt], /thinking [on|off], "
        "/status, /log, /blame [prompt], /revert <id>, /restore, /help, /quit"
    )
    last_prompt = ""
    last_reply = ""
    pending_receipt: PolicyReceipt | None = None
    pending_choices: dict[str, PolicyReceipt] = {}

    def _restore_factory_w0() -> None:
        with torch.no_grad():
            for l_i, w_c in w0_all.items():
                backbone.get_ffn_proj(layers[l_i]).weight.copy_(w_c.to(torch.bfloat16).to(dev))

    def _generate_chat_raw(prompt_ids: list[int], base_max_new: int = 64) -> str:
        max_nt = harness.generation_max_new_tokens(base_max_new)
        raw_out = batched_greedy_generate(
            model, tok, [prompt_ids], harness.pad_id, harness.eos_set, dev, batch_size=1, max_new_tokens=max_nt
        )[0]
        if harness.is_thinking_active() and not harness.clean_first_line(raw_out):
            raw_ret = batched_greedy_generate(
                model,
                tok,
                [prompt_ids],
                harness.pad_id,
                harness.eos_set,
                dev,
                batch_size=1,
                max_new_tokens=max(768, 2 * max_nt),
            )[0]
            if harness.clean_first_line(raw_ret):
                raw_out = raw_ret
        return raw_out

    def _apply_receipt(rec: PolicyReceipt) -> None:
        nonlocal bundle, receipts
        cand_receipts = [r for r in receipts if r.id != rec.id] + [rec]
        use_v2_span = isinstance(bundle, BlockLedger) or bool(
            bundle_dir_work is not None and (bundle_dir_work / "gfn_block_manifest.json").exists()
        )

        with tempfile.TemporaryDirectory(prefix="gfn_studio_bundle_") as tmp_b:
            tmp_root = Path(tmp_b)
            staged_bdir = tmp_root / "staged_bundle"
            staged_yaml = tmp_root / "staged_policies.yaml"
            save_policies_yaml(staged_yaml, cand_receipts)

            if use_v2_span:
                _restore_factory_w0()
                retired_keep = set(bundle.retired_policy_ids) if isinstance(bundle, BlockLedger) else set()
                retired_keep.discard(rec.id)
                scorecard = compile_span_policy_book(
                    model,
                    tok,
                    cand_receipts,
                    out_dir=staged_bdir,
                    model_id=args.model,
                    dtype=torch.bfloat16,
                    policies_yaml_path=staged_yaml,
                    strict_verify=True,
                    retired_policy_ids=retired_keep,
                )
                if not scorecard.get("passed", False):
                    print(f"  [FAIL-CLOSED] Verification failed ({scorecard.get('status')}); active weights unchanged.")
                    if bundle is not None:
                        bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                    else:
                        _restore_factory_w0()
                    return
                receipts = cand_receipts
                if policies_yaml_path is not None:
                    policies_yaml_path.parent.mkdir(parents=True, exist_ok=True)
                    policies_yaml_path.write_bytes(staged_yaml.read_bytes())
                    print(f"  Auto-generated GitOps receipt in {policies_yaml_path} (id={rec.id}, lifecycle={rec.lifecycle})")
                loaded_v2 = BlockLedger.load(staged_bdir)
                if bundle_dir_work is not None:
                    loaded_v2.export_peft(bundle_dir_work, include_objects=True)
                    for aux_f in ("policies.yaml", "scorecard.json", "bundle.lock.json"):
                        src_a = staged_bdir / aux_f
                        if src_a.exists():
                            (bundle_dir_work / aux_f).write_bytes(src_a.read_bytes())
                bundle = loaded_v2
                bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                print(f"  [VERIFIED v2] Compiled {rec.id} ({scorecard['compile_wall_s']} s) | active={bundle.active_rule_ids}")
                return

            scorecard = compile_policy_book(
                model,
                tok,
                harness,
                cand_receipts,
                out_dir=staged_bdir,
                dev=dev,
                dtype=torch.bfloat16,
                policies_yaml_path=staged_yaml,
                strict_verify=True,
                w0_cpu_cache=w0_all,
            )
            if not scorecard.get("passed", False):
                print(f"  [FAIL-CLOSED] Verification failed ({scorecard.get('status')}); active weights unchanged.")
                if bundle is not None:
                    bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                else:
                    _restore_factory_w0()
                return

            receipts = cand_receipts
            if policies_yaml_path is not None:
                policies_yaml_path.parent.mkdir(parents=True, exist_ok=True)
                policies_yaml_path.write_bytes(staged_yaml.read_bytes())
                print(f"  Auto-generated GitOps receipt in {policies_yaml_path} (id={rec.id}, lifecycle={rec.lifecycle})")

            if int(scorecard.get("compiled_rule_count", 0)) == 0:
                if bundle_dir_work is not None:
                    bundle_dir_work.mkdir(parents=True, exist_ok=True)
                    for stale_f in (
                        "adapter_model.safetensors",
                        "adapter_config.json",
                        "gfn_ledger.npz",
                        "gfn_manifest.json",
                        "bundle.lock.json",
                    ):
                        (bundle_dir_work / stale_f).unlink(missing_ok=True)
                    if (staged_bdir / "scorecard.json").exists():
                        (bundle_dir_work / "scorecard.json").write_bytes((staged_bdir / "scorecard.json").read_bytes())
                _restore_factory_w0()
                bundle = None
                print(f"  [NO-OP] Factory W0 already satisfies {rec.id}; no weight delta needed.")
                return

            final_bdir = staged_bdir
            if bundle_dir_work is not None:
                bundle_dir_work.mkdir(parents=True, exist_ok=True)
                for fname in (
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "gfn_ledger.npz",
                    "gfn_manifest.json",
                    "policies.yaml",
                    "scorecard.json",
                    "bundle.lock.json",
                ):
                    src_f = staged_bdir / fname
                    if src_f.exists():
                        (bundle_dir_work / fname).write_bytes(src_f.read_bytes())
                final_bdir = bundle_dir_work

            bundle = GFNBundle.load(final_bdir, expected_model_id=args.model, expected_num_layers=len(layers))
            bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
            pol_rep = next((p for p in scorecard.get("policies", []) if p.get("id") == rec.id), {})
            print(
                f"  [VERIFIED] Compiled {rec.id} ({scorecard['compile_wall_s']} s) | "
                f"unseen_phrasings={pol_rep.get('unseen_phrasing_hits', 'n/a')} | "
                f"guards={pol_rep.get('guard_preserve_hits', 'n/a')}"
            )

    while True:
        prompt_tag = f"{args.model.split('/')[-1]}> "
        if replay_lines is not None:
            if replay_idx >= len(replay_lines):
                return 0
            line = replay_lines[replay_idx]
            replay_idx += 1
            print(f"{prompt_tag}{line}")
        else:
            try:
                line = input(prompt_tag).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0

        if not line:
            continue
        if line in ("/quit", "/exit"):
            return 0
        if line == "/help":
            print("  /pinch <old> -> <new> [--unless '<waiver>'] [--temporary] [--ticket <ID>] [--apply]")
            print("  /pinch choose A|B   Confirm business scope when a package/flag diff is ambiguous")
            print("  /pinch apply        Compile pending receipt into policies.yaml + PEFT .safetensors")
            print("  /diff [prompt]      Compare factory W0 vs. active GFN adapter output side-by-side")
            print("  /thinking [on|off]  Inspect or switch reasoning mode on toggle-capable models")
            print("  /blame [prompt]     Rank active commits by multi-layer counterfactual KKT impact")
            print("  /revert <rule_id>   Retire one rule in milliseconds via KKT rollback (0 retraining)")
            print("  /status | /log      Inspect discovered model capabilities & active/tombstoned rules")
            print("  /restore | /quit    Reset weights to factory W0 or exit Studio")
            continue
        if line == "/status":
            rsn_desc = "none"
            if harness.reasoning_spec is not None:
                mode_lbl = "on" if harness.is_thinking_active() else "off"
                tog_lbl = "toggleable" if harness.reasoning_spec.supports_thinking_off else "always-on"
                rsn_desc = f"{tog_lbl} (current={mode_lbl})"
            print(
                f"  Model: {args.model} | topology={backbone.norm_topology} | "
                f"layers={len(layers)} | reasoning={rsn_desc}"
            )
            if bundle is None:
                print("  Bundle: factory W0 (0 active rules)")
            else:
                print(
                    f"  Bundle: {len(bundle.active_rule_ids)} active {bundle.active_rule_ids} | "
                    f"{len(bundle.tombstoned_rule_ids)} tombstoned {sorted(bundle.tombstoned_rule_ids)}"
                )
            continue
        if line.startswith("/thinking"):
            parts_th = line.split()
            if harness.reasoning_spec is None:
                print("  Model template does not expose a separate reasoning block.")
                continue
            if len(parts_th) == 1:
                cur_m = "on" if harness.is_thinking_active() else "off"
                print(
                    f"  Reasoning mode: {cur_m} "
                    f"(supports_off={harness.reasoning_spec.supports_thinking_off})"
                )
                continue
            want_m = parts_th[1].strip().lower()
            if want_m not in ("on", "off"):
                print("  Usage: /thinking [on|off]")
                continue
            if want_m == "off" and not harness.reasoning_spec.supports_thinking_off:
                print("  Model reasoning protocol is always-on and cannot be switched off.")
                continue
            harness.reasoning_mode = want_m
            print(f"  Switched reasoning_mode -> {want_m} (using the same active adapter).")
            continue
        if line.startswith("/diff"):
            parts_d = line.split(maxsplit=1)
            q_diff = parts_d[1].strip() if len(parts_d) > 1 else last_prompt
            if not q_diff:
                print("  Provide a prompt (`/diff <prompt>`) or ask a question in chat first.")
                continue
            p_diff_ids = harness.encode_prompt(q_diff)
            _restore_factory_w0()
            w0_raw = _generate_chat_raw(p_diff_ids, base_max_new=64)
            w0_line = harness.clean_first_line(w0_raw)
            if bundle is None:
                print(f"  W0 (factory): {w0_line}")
                print("  GFN (active): <no active bundle; identical to W0>")
            else:
                bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                gfn_raw = _generate_chat_raw(p_diff_ids, base_max_new=64)
                gfn_line = harness.clean_first_line(gfn_raw)
                print(f"  W0  (factory): {w0_line}")
                print(f"  GFN (active):  {gfn_line}")
            continue
        if line == "/log":
            if bundle is None:
                print("  No active policy bundle loaded (factory W0).")
            else:
                print(f"  Active rules ({len(bundle.active_rule_ids)}): {bundle.active_rule_ids}")
                print(f"  Tombstoned rules ({len(bundle.tombstoned_rule_ids)}): {sorted(bundle.tombstoned_rule_ids)}")
            if policies_yaml_path and policies_yaml_path.exists():
                print(f"  GitOps receipt file: {policies_yaml_path}")
            continue
        if line == "/restore":
            if drift_read_only:
                print("  [READ-ONLY] /restore is disabled under --allow-base-drift inspection mode.")
                continue
            with torch.no_grad():
                for l_i, w_c in w0_all.items():
                    backbone.get_ffn_proj(layers[l_i]).weight.copy_(w_c.to(torch.bfloat16).to(dev))
            bundle = None
            receipts.clear()
            pending_receipt = None
            pending_choices.clear()
            print("  Restored in-memory model weights to factory W0 for this session (disk bundle/YAML unchanged).")
            continue
        if line == "/pinch apply":
            if drift_read_only:
                print("  [READ-ONLY] /pinch is disabled under --allow-base-drift. Run `gfn rebase --onto <model>` first.")
                continue
            if pending_receipt is None:
                print("  No pending /pinch preview to apply.")
                continue
            rec_use = pending_receipt
            pending_receipt = None
            _apply_receipt(rec_use)
            continue
        if line.startswith("/pinch choose "):
            if drift_read_only:
                print("  [READ-ONLY] /pinch is disabled under --allow-base-drift. Run `gfn rebase --onto <model>` first.")
                continue
            choice_key = line.split(maxsplit=2)[2].strip().upper()
            if choice_key not in pending_choices:
                print(f"  Unknown scope option {choice_key!r}; available: {sorted(pending_choices.keys())}")
                continue
            pending_receipt = pending_choices[choice_key]
            pending_choices.clear()
            print(f"  Selected scope {choice_key}: {pending_receipt.scope}")
            print("  Run `/pinch apply` to auto-generate policies.yaml and verify.")
            continue
        if line.startswith("/pinch"):
            if drift_read_only:
                print("  [READ-ONLY] /pinch is disabled under --allow-base-drift. Run `gfn rebase --onto <model>` first.")
                continue
            try:
                parsed = parse_pinch_command(line)
            except ValueError as exc:
                pending_receipt = None
                pending_choices.clear()
                print(f"  {exc}")
                continue
            try:
                prop = propose_pinch(
                    repro_prompt=last_prompt,
                    observed_reply=last_reply,
                    old_fragment=parsed["old"],
                    new_fragment=parsed["new"],
                    except_when=parsed["except_when"],
                    temporary=parsed["temporary"],
                    ticket=parsed["ticket"],
                    rule_id=parsed["id"],
                    scope_choice=parsed["scope_choice"],
                )
            except ValueError as exc:
                pending_receipt = None
                pending_choices.clear()
                print(f"  [UNSUPPORTED] {exc}")
                continue
            if prop.status in ("unsupported", "observed_no_op"):
                pending_receipt = None
                pending_choices.clear()
                print(f"  [{prop.status.upper()}] {prop.message}")
                continue
            if prop.status == "needs_scope":
                pending_receipt = None
                pending_choices = {k: r for k, _desc, r in prop.scope_choices}
                print(f"  [NEEDS SCOPE] {prop.message}")
                for opt_k, opt_desc, _r in prop.scope_choices:
                    print(f"    [{opt_k}] {opt_desc}")
                print("  Confirm with `/pinch choose A` or `/pinch choose B`.")
                continue
            assert prop.receipt is not None
            pending_choices.clear()
            pending_receipt = prop.receipt
            print(f"  [PREVIEW] id={pending_receipt.id} | lifecycle={pending_receipt.lifecycle}")
            print(f"    scope: {pending_receipt.scope}")
            print(f"    diff:  {pending_receipt.observed_before!r} -> {pending_receipt.required_after!r}")
            if pending_receipt.except_when:
                print(f"    except_when: {pending_receipt.except_when}")
            if prop.sibling_preview:
                print(f"    untouched_sibling: {prop.sibling_preview[0]!r} -> {prop.sibling_preview[1]!r}")
            if parsed["apply_now"]:
                rec_now = pending_receipt
                pending_receipt = None
                _apply_receipt(rec_now)
            else:
                print("  Run `/pinch apply` to write policies.yaml and run automated CI verification.")
            continue
        if line == "/revert" or line.startswith("/revert "):
            if drift_read_only:
                print("  [READ-ONLY] /revert is disabled under --allow-base-drift. Run `gfn rebase --onto <model>` first.")
                continue
            if bundle is None:
                print("  No bundle loaded.")
                continue
            parts_rev = line.split(maxsplit=1)
            active_ids = list(bundle.active_rule_ids)
            if len(parts_rev) < 2 or not parts_rev[1].strip():
                print(f"  Usage: /revert <rule_id> | active rules: {active_ids}")
                continue
            raw_rid = parts_rev[1].strip()
            if raw_rid in active_ids:
                rid = raw_rid
            else:
                pref_matches = [aid for aid in active_ids if aid.lower().startswith(raw_rid.lower())]
                if len(pref_matches) == 1:
                    rid = pref_matches[0]
                else:
                    print(f"  [ERROR] Unknown or ambiguous rule {raw_rid!r}; active rules: {active_ids}")
                    continue
            if isinstance(bundle, BlockLedger):
                bundle = bundle.revert(rid, retire=True)
                if bundle_dir_work is not None:
                    bundle.export_peft(bundle_dir_work, include_objects=True)
                    bundled_p = bundle_dir_work / "policies.yaml"
                    if bundled_p.exists():
                        kept_b = [r for r in load_policies_yaml(bundled_p) if r.id != rid]
                        save_policies_yaml(bundled_p, kept_b)
                bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                receipts = [r for r in receipts if r.id != rid]
                if policies_yaml_path is not None and policies_yaml_path.exists():
                    save_policies_yaml(policies_yaml_path, receipts)
                print(f"  Reverted {rid} from v2 BlockLedger (active={bundle.active_rule_ids}).")
            else:
                bundle, rep = bundle.revert_rules({rid}, persist_dir=bundle_dir_work)
                bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                receipts = [r for r in receipts if r.id != rid]
                if policies_yaml_path is not None and policies_yaml_path.exists():
                    save_policies_yaml(policies_yaml_path, receipts)
                print(f"  Reverted {rid} in {rep['kkt_compute_ms']} ms (KKT certified={rep['all_stages_kkt_certified']}).")
            continue
        if line.startswith("/blame"):
            if bundle is None:
                print("  No bundle loaded.")
                continue
            parts = line.split(maxsplit=1)
            q_txt = parts[1].strip() if len(parts) > 1 else last_prompt
            if not q_txt:
                print("  Provide a prompt or ask a question first.")
                continue
            rep = bundle.blame_prompt(model, tok, harness, layers, w0_all, q_txt, dev, torch.bfloat16)
            bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
            print(f"  Blamed rule: {rep['blamed_rule_id']} | top3={rep.get('top3')} ({rep.get('blame_ms')} ms)")
            continue

        last_prompt = line
        if bundle is not None:
            bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
        else:
            _restore_factory_w0()
        p_ids = harness.encode_prompt(line)
        raw = _generate_chat_raw(p_ids, base_max_new=64)
        ans = harness.clean_first_line(raw)
        last_reply = ans
        print(strip_special_suffix(raw, special_tokens=harness.special_stop_strings))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gfn", description="NeuroGit-GFN Neural Policy Compiler & Version Control CLI")
    parser.add_argument("-V", "--version", action="version", version=f"gfn {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_comp = sub.add_parser("compile", help="Compile policies.yaml into a verified stock-vLLM PEFT bundle")
    p_comp.add_argument("--model", required=True)
    p_comp.add_argument("--policies", required=True)
    p_comp.add_argument("--out-dir", required=True)
    p_comp.add_argument(
        "--backend",
        choices=("span", "kkt"),
        default="span",
        help="Compiler backend: 'span' (v2 default, multi-layer chat + coding agents) or 'kkt' (v1 closed-form KKT).",
    )
    p_comp.add_argument("--rank", type=int, default=4, help="Per-commit LoRA rank for `--backend span` (default: 4)")
    p_comp.add_argument("--epochs", type=int, default=9, help="Epochs per commit for `--backend span` (default: 9)")
    p_comp.add_argument("--verify", action="store_true", default=False, help="Fail closed if admission / CI checks fail")
    p_comp.add_argument("--local-only", action="store_true", default=False)
    p_comp.set_defaults(func=_cmd_compile)

    p_chk = sub.add_parser("check-base", help="CPU-only zero-GPU base-checkpoint W0 fingerprint verification")
    p_chk.add_argument("--bundle-dir", required=True)
    p_chk.add_argument("--model", default="", help="Base model path or repo ID (defaults to bundle manifest model_id)")
    p_chk.add_argument("--quick", action="store_true", default=False, help="Run fast ~15ms weights_probe + config + tokenizer check")
    p_chk.add_argument("--strict", action="store_true", default=False, help="Fail closed (exit 2) on legacy bundles lacking base_checkpoint")
    p_chk.add_argument("--local-only", action="store_true", default=False)
    p_chk.set_defaults(func=_cmd_check_base)

    p_reb = sub.add_parser("rebase", help="Replay active non-retired policies cleanly onto a new/fine-tuned `--onto` base checkpoint")
    p_reb.add_argument("--bundle-dir", required=True)
    p_reb.add_argument("--onto", required=True, help="Target base model path or HF repo ID")
    p_reb.add_argument("--out-dir", required=True, help="Output directory for the rebased bundle (must differ from --bundle-dir)")
    p_reb.add_argument("--policies", default="", help="Optional policies.yaml override for legacy bundles without bundled policies.yaml")
    p_reb.add_argument("--backend", choices=("auto", "span", "kkt"), default="auto")
    p_reb.add_argument("--rank", type=int, default=4)
    p_reb.add_argument("--epochs", type=int, default=9)
    p_reb.add_argument("--verify", action="store_true", default=False)
    p_reb.add_argument("--local-only", action="store_true", default=False)
    p_reb.set_defaults(func=_cmd_rebase)

    p_rev = sub.add_parser("revert", help="Surgically revert one or more policy IDs from a saved bundle on disk (v1 or v2)")
    p_rev.add_argument("--bundle-dir", required=True)
    p_rev.add_argument("--rules", nargs="+", required=True)
    p_rev.add_argument("--out-dir", default="")
    p_rev.add_argument("--policies", default="")
    p_rev.set_defaults(func=_cmd_revert)

    p_bl = sub.add_parser("blame", help="Run cold multi-layer counterfactual attribution on a prompt (v1 KKT or v2 Span)")
    p_bl.add_argument("--bundle-dir", required=True)
    p_bl.add_argument("--prompt", required=True)
    p_bl.add_argument("--model", default="", help="Optional explicit base model path/repo override")
    p_bl.add_argument("--allow-base-drift", action="store_true", default=False)
    p_bl.add_argument("--strict-base", action="store_true", default=False)
    p_bl.add_argument("--local-only", action="store_true", default=False)
    p_bl.set_defaults(func=_cmd_blame)

    p_exp = sub.add_parser("export-merged", help="Export merged .safetensors checkpoint for GGUF / full-model serving (v1 or v2)")
    p_exp.add_argument("--model", required=True)
    p_exp.add_argument("--bundle-dir", required=True)
    p_exp.add_argument("--out-dir", required=True)
    p_exp.add_argument("--allow-base-drift", action="store_true", default=False)
    p_exp.add_argument("--strict-base", action="store_true", default=False)
    p_exp.add_argument("--local-only", action="store_true", default=False)
    p_exp.set_defaults(func=_cmd_export_merged)

    p_ch = sub.add_parser("chat", help="Launch interactive Staging Weight Surgery Studio (/pinch -> GitOps PR)")
    p_ch.add_argument("--model", required=True)
    p_ch.add_argument("--bundle-dir", default="")
    p_ch.add_argument("--policies", default="")
    p_ch.add_argument("--replay", default="")
    p_ch.add_argument("--allow-base-drift", action="store_true", default=False)
    p_ch.add_argument("--strict-base", action="store_true", default=False)
    p_ch.add_argument("--full-check", action="store_true", default=False)
    p_ch.add_argument("--local-only", action="store_true", default=False)
    p_ch.set_defaults(func=_cmd_chat)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
