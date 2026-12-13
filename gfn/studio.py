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
    receipt_to_span_rule,
    save_policies_yaml,
)
from gfn.block_ledger import (
    VLLM_ALLOWED_LORA_RANKS,
    BlockLedger,
    compute_base_fingerprint,
    next_vllm_rank_cap,
)
from gfn.bundle import GFNBundle, export_merged_model_dir
from gfn.cgen import WoodburyOp, build_c_inv_woodbury, default_cgen_cache_dir
from gfn.compiler import CompilerConfig, PolicySpec, compile_policies, compute_dynamic_atom_budget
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
from gfn.kkt2_commit import KKT2CompileConfig, compile_kkt2_commit, compile_kkt2_policy_book
from gfn.span_data import CommitAdmissionError, SpanCompileConfig


def _normalize_backend(raw_backend: str | None, *, default: str = "kkt2") -> str:
    b = str(raw_backend or default).strip().lower()
    if b == "span":
        print(
            "[DEPRECATION] `--backend span` is deprecated; use `--backend kkt2` (default, zero-backprop) "
            "or `--backend span-experimental` (opt-in AdamW).",
            file=sys.stderr,
        )
        return "span-experimental"
    return b


def _is_v2_ledger_backend(backend: str) -> bool:
    return backend in ("kkt2", "span-experimental")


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
    backend = _normalize_backend(getattr(args, "backend", "kkt2"), default="kkt2")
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
    if _is_v2_ledger_backend(backend) and pol_path.suffix.lower() not in (".yaml", ".yml"):
        print(
            json.dumps(
                {
                    "status": "unsupported_input_format",
                    "passed": False,
                    "error": f"Raw JSON PolicySpec files require `--backend kkt`; `--backend {backend}` expects policies.yaml.",
                },
                indent=2,
            )
        )
        return 2

    model, tok, dev = load_causal_lm(args.model, dtype=torch.bfloat16, local_only=args.local_only)

    if pol_path.suffix.lower() in (".yaml", ".yml"):
        receipts = load_policies_yaml(pol_path)
        if backend == "kkt2":
            kkt2_cfg = KKT2CompileConfig(
                max_rank=int(getattr(args, "max_rank", 16)),
                serving_dtype="bfloat16",
                strict_admission=bool(args.verify),
            )
            scorecard = compile_kkt2_policy_book(
                model,
                tok,
                receipts,
                out_dir=Path(args.out_dir),
                model_id=args.model,
                dtype=torch.bfloat16,
                policies_yaml_path=pol_path,
                strict_verify=bool(args.verify),
                cfg=kkt2_cfg,
                progress_cb=lambda m: print(f"[gfn compile kkt2] {m}", file=sys.stderr, flush=True),
            )
            print(json.dumps(scorecard, indent=2))
            return 0 if scorecard.get("passed", False) else 2

        if backend == "span-experimental":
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
                progress_cb=lambda m: print(f"[gfn compile span-experimental] {m}", file=sys.stderr, flush=True),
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
        man_be = str(manifest.get("backend", "kkt2"))
        default_backend = "span-experimental" if man_be in ("span", "span-experimental") else "kkt2"
    else:
        retired_ids = {str(x) for x in manifest.get("tombstoned_rule_ids", [])}
        default_backend = "kkt"

    req_reb = _normalize_backend(getattr(args, "backend", "auto"), default="auto")
    backend = default_backend if req_reb == "auto" else req_reb
    all_receipts = load_policies_yaml(pol_path)
    active_receipts = [r for r in all_receipts if r.id not in retired_ids]

    model, tok, dev = load_causal_lm(args.onto, dtype=torch.bfloat16, local_only=bool(args.local_only))
    if backend == "kkt2":
        kkt2_cfg = KKT2CompileConfig(
            max_rank=int(getattr(args, "max_rank", 16)),
            serving_dtype="bfloat16",
            strict_admission=bool(args.verify),
        )
        scorecard = compile_kkt2_policy_book(
            model,
            tok,
            active_receipts,
            out_dir=odir,
            model_id=args.onto,
            dtype=torch.bfloat16,
            policies_yaml_path=pol_path,
            strict_verify=bool(args.verify),
            cfg=kkt2_cfg,
            retired_policy_ids=retired_ids,
            progress_cb=lambda m: print(f"[gfn rebase kkt2] {m}", file=sys.stderr, flush=True),
        )
        scorecard["rebased_from_bundle"] = str(bdir)
        scorecard["excluded_retired_rule_ids"] = sorted(retired_ids)
        print(json.dumps(scorecard, indent=2))
        return 0 if scorecard.get("passed", False) else 2

    if backend == "span-experimental":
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
            progress_cb=lambda m: print(f"[gfn rebase span-experimental] {m}", file=sys.stderr, flush=True),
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
        ed_layers = sorted({li for c in active for li in c.factors.keys()})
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
    req_backend = _normalize_backend(getattr(args, "backend", "kkt"), default="kkt")
    active_backend = "kkt2" if req_backend == "auto" else req_backend
    if bundle_dir_work and ((bundle_dir_work / "gfn_manifest.json").exists() or (bundle_dir_work / "gfn_block_manifest.json").exists()):
        fmt, expected_bc, _man = read_bundle_base_checkpoint(bundle_dir_work)
        if fmt == "v2_span":
            man_be = str(_man.get("backend", "kkt2"))
            loaded_backend = "span-experimental" if man_be in ("span", "span-experimental") else "kkt2"
        else:
            loaded_backend = "kkt"
        if req_backend not in ("auto", loaded_backend):
            print(
                f"[ERROR] Existing bundle in {bundle_dir_work} is {loaded_backend!r}, "
                f"conflicting with `--backend {req_backend}`.",
                file=sys.stderr,
            )
            return 2
        active_backend = loaded_backend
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

    use_color = bool(replay_lines is None and sys.stdout.isatty())
    c_bold = "\033[1m" if use_color else ""
    c_dim = "\033[2m" if use_color else ""
    c_cyan = "\033[36m" if use_color else ""
    c_green = "\033[32m" if use_color else ""
    c_yellow = "\033[33m" if use_color else ""
    c_red = "\033[31m" if use_color else ""
    c_reset = "\033[0m" if use_color else ""

    per_commit_rank = max(
        1,
        int(getattr(args, "max_rank", 16))
        if active_backend == "kkt2"
        else int(getattr(args, "rank", 4)),
    )
    d_ff_model = int(backbone.get_ffn_proj(layers[0]).weight.shape[1]) if layers else 0
    kkt_atom_cap = compute_dynamic_atom_budget(max(1, len(receipts), 20), d_ff_model, CompilerConfig()) if d_ff_model > 0 else 16
    c_inv_session_cache: dict[int, WoodburyOp] = {}

    def _capacity_line() -> str:
        n_act = len(bundle.active_rule_ids) if bundle is not None else 0
        if _is_v2_ledger_backend(active_backend):
            tot_r = sum(c.rank for c in bundle.active_commits()) if isinstance(bundle, BlockLedger) else 0
            max_r = int(VLLM_ALLOWED_LORA_RANKS[-1])
            slots_left = max(0, (max_r - tot_r) // max(1, per_commit_rank))
            bucket = next_vllm_rank_cap(tot_r) if tot_r > 0 else next_vllm_rank_cap(per_commit_rank)
            ver_left = max(0, 10 - n_act)
            nkl_part = ""
            if isinstance(bundle, BlockLedger) and bundle.active_commits():
                max_nkl = max(float(c.diagnostics.get("eval_neutral_kl", 0.0) or 0.0) for c in bundle.active_commits())
                nkl_part = f" | max_nkl={max_nkl:.4f}/0.05"
            return (
                f"{n_act} active | rank {tot_r}/{max_r} (vLLM --max-lora-rank {bucket}) | "
                f"+{slots_left} PEFT slots (verified <=10 simultaneous, +{ver_left} in tested zone){nkl_part}"
            )
        return (
            f"{n_act} active | KKT null-space budget ~{kkt_atom_cap} atoms/layer "
            f"(d_ff={d_ff_model}; empirically verified <=20 rules)"
        )

    def _print_pinches_table(*, include_summary: bool = True) -> None:
        rec_map = {r.id: r for r in receipts}
        act_ids = list(bundle.active_rule_ids) if bundle is not None else []
        ret_ids = sorted(bundle.tombstoned_rule_ids) if bundle is not None else []
        if include_summary:
            print(f"  {c_bold}Capacity:{c_reset} {_capacity_line()}")
        if not act_ids:
            print(f"  {c_dim}Active pinches (0): none — running clean factory W0 weights.{c_reset}")
        else:
            print(f"  {c_bold}Active pinches ({len(act_ids)}):{c_reset}")
            commit_by_pid = (
                {c.policy_id: c for c in bundle.active_commits()} if isinstance(bundle, BlockLedger) else {}
            )
            for idx_p, pid in enumerate(act_ids, start=1):
                rec_i = rec_map.get(pid)
                diff_s = f"{rec_i.observed_before!r} -> {rec_i.required_after!r}" if rec_i else "(loaded from bundle)"
                lc_s = rec_i.lifecycle if rec_i else "active"
                extra_s = ""
                if pid in commit_by_pid:
                    cm = commit_by_pid[pid]
                    nkl_v = cm.diagnostics.get("eval_neutral_kl")
                    extra_s = f" | r={cm.rank}" + (f" nkl={nkl_v}" if nkl_v is not None else "")
                print(f"    {idx_p}. {c_cyan}{pid}{c_reset} [{lc_s}{extra_s}]  {diff_s}")
        if ret_ids:
            print(f"  {c_dim}Retired / tombstoned ({len(ret_ids)}): {ret_ids}{c_reset}")
        if include_summary:
            if policies_yaml_path is not None:
                p_abs = policies_yaml_path.resolve()
                st_p = "saved" if p_abs.exists() else "not created yet"
                print(f"  {c_dim}Policies file:{c_reset} {p_abs} ({st_p})")
            else:
                print(f"  {c_dim}Policies file:{c_reset} (in-memory only; pass --policies ./policies.yaml to persist)")
            if bundle_dir_work is not None:
                b_abs = bundle_dir_work.resolve()
                ad_p = b_abs / "adapter_model.safetensors"
                st_b = f"adapter saved ({ad_p.stat().st_size / (1024 * 1024):.2f} MB)" if ad_p.exists() else "not exported yet"
                print(f"  {c_dim}Bundle dir:   {c_reset} {b_abs} ({st_b})")
            else:
                print(f"  {c_dim}Bundle dir:   {c_reset} (in-memory only; pass --bundle-dir ./bundle to persist)")

    chat_max_tokens = max(16, min(8192, int(getattr(args, "max_tokens", 512))))

    def _print_studio_banner() -> None:
        pol_disp = str(policies_yaml_path.resolve()) if policies_yaml_path is not None else "(in-memory only)"
        bun_disp = str(bundle_dir_work.resolve()) if bundle_dir_work is not None else "(in-memory only)"
        if bundle_dir_work is not None and (bundle_dir_work / "adapter_model.safetensors").exists():
            ad_mb = (bundle_dir_work / "adapter_model.safetensors").stat().st_size / (1024 * 1024)
            bun_disp += f" ({ad_mb:.2f} MB)"
        hdr = f"NeuroGit-GFN Studio v{__version__}"
        bar = "─" * max(12, 74 - len(hdr))
        print(f"{c_cyan}{c_bold}╭─ {hdr} {bar}╮{c_reset}")
        print(f"  Model:    {c_bold}{args.model}{c_reset} ({len(layers)}L {backbone.norm_topology}) | device={dev}")
        be_desc = (
            f" (zero-backprop universal KKT, max_r={int(getattr(args, 'max_rank', 16))})"
            if active_backend == "kkt2"
            else (
                f" (opt-in AdamW, r={per_commit_rank}/commit, epochs={int(getattr(args, 'epochs', 9))})"
                if active_backend == "span-experimental"
                else " (v1 closed-form KKT)"
            )
        )
        print(f"  Backend:  {c_bold}{active_backend}{c_reset}{be_desc} | max_tokens={chat_max_tokens}")
        print(f"  Policies: {pol_disp}")
        print(f"  Bundle:   {bun_disp}")
        print(f"  Capacity: {_capacity_line()}")
        print(f"{c_cyan}╰{'─' * 77}╯{c_reset}")
        if drift_read_only:
            print(
                f"{c_yellow}[READ-ONLY BASE-DRIFT INSPECTION MODE]{c_reset} Active bundle was compiled against a different base checkpoint. "
                "/pinch and /revert are disabled; run `gfn rebase --onto <model>` to recompile safely."
            )
        if bundle is not None and bundle.active_rule_ids:
            _print_pinches_table(include_summary=False)
        print(
            f"{c_dim}Commands: /pinch <old|*> -> <new>, /apply, /cancel, /pinches, /diff, /blame, "
            f"/revert <id>, /clear, /max-tokens <N>, /status, /thinking, /restore, /help, /quit{c_reset}"
        )

    _print_studio_banner()
    last_prompt = ""
    last_reply = ""
    last_full_reply = ""
    chat_history: list[dict[str, str]] = []
    last_rendered_messages: tuple[tuple[str, str], ...] = ()
    pending_receipt: PolicyReceipt | None = None
    pending_choices: dict[str, PolicyReceipt] = {}
    max_history_turns = 12

    def _encode_span_dialog(messages: list[dict[str, str]]) -> list[int]:
        tpl_kw = (
            harness.reasoning_spec.template_kwargs(harness.is_thinking_active())
            if harness.reasoning_spec is not None
            else {}
        )
        if callable(getattr(tok, "apply_chat_template", None)) and getattr(tok, "chat_template", None):
            rendered = str(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **tpl_kw))
        else:
            rendered = "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages) + "\nassistant: "
        return [int(x) for x in tok.encode(rendered, add_special_tokens=False)]

    def _visible_reply_text(raw_txt: str) -> str:
        if harness.reasoning_spec is not None:
            ex_r = harness.extract_response(raw_txt)
            vis = str(ex_r.get("visible_text") or "").strip()
            if vis:
                return vis
        return strip_special_suffix(raw_txt, special_tokens=harness.special_stop_strings)

    def _restore_factory_w0() -> None:
        with torch.no_grad():
            for l_i, w_c in w0_all.items():
                backbone.get_ffn_proj(layers[l_i]).weight.copy_(w_c.to(torch.bfloat16).to(dev))

    def _generate_chat_raw(prompt_ids: list[int], base_max_new: int | None = None) -> tuple[str, int]:
        eff_base = chat_max_tokens if base_max_new is None else int(base_max_new)
        max_nt = harness.generation_max_new_tokens(eff_base)
        raw_out = batched_greedy_generate(
            model, tok, [prompt_ids], harness.pad_id, harness.eos_set, dev, batch_size=1, max_new_tokens=max_nt
        )[0]
        if harness.is_thinking_active() and not harness.clean_first_line(raw_out):
            retry_cap = max(768, 2 * max_nt)
            raw_ret = batched_greedy_generate(
                model,
                tok,
                [prompt_ids],
                harness.pad_id,
                harness.eos_set,
                dev,
                batch_size=1,
                max_new_tokens=retry_cap,
            )[0]
            if harness.clean_first_line(raw_ret):
                return raw_ret, retry_cap
        return raw_out, max_nt

    def _was_truncated(raw_txt: str, cap: int) -> bool:
        if any(sp and sp in raw_txt for sp in harness.special_stop_strings):
            return False
        try:
            n_toks = len(tok.encode(raw_txt, add_special_tokens=False))
        except Exception:
            return False
        return n_toks >= max(1, cap - 2)

    def _apply_receipt(rec: PolicyReceipt) -> None:
        nonlocal bundle, receipts
        cand_receipts = [r for r in receipts if r.id != rec.id] + [rec]
        use_v2_ledger = _is_v2_ledger_backend(active_backend) or isinstance(bundle, BlockLedger) or bool(
            bundle_dir_work is not None and (bundle_dir_work / "gfn_block_manifest.json").exists()
        )

        with tempfile.TemporaryDirectory(prefix="gfn_studio_bundle_") as tmp_b:
            tmp_root = Path(tmp_b)
            staged_bdir = tmp_root / "staged_bundle"
            staged_yaml = tmp_root / "staged_policies.yaml"
            save_policies_yaml(staged_yaml, cand_receipts)

            if use_v2_ledger:
                _restore_factory_w0()
                use_kkt2 = active_backend != "span-experimental"
                if use_kkt2:
                    print(
                        f"  [COMPILING kkt2] {rec.id} via --backend kkt2 (zero-backprop universal KKT)...",
                        flush=True,
                    )
                    kkt2_cfg = KKT2CompileConfig(
                        max_rank=int(getattr(args, "max_rank", 16)),
                        serving_dtype="bfloat16",
                        strict_admission=True,
                    )
                    try:
                        rule = receipt_to_span_rule(rec)
                        base_fp = (
                            next(iter(bundle.commits.values())).base_fingerprint
                            if (isinstance(bundle, BlockLedger) and bundle.commits)
                            else compute_base_fingerprint(model, tokenizer=tok, model_id=args.model)
                        )
                        if not c_inv_session_cache:
                            last_li = len(layers) - 1
                            c_inv_session_cache.update(
                                build_c_inv_woodbury(
                                    model,
                                    tok,
                                    layers,
                                    backbone.ffn_rel_path,
                                    [last_li],
                                    lam_rel=kkt2_cfg.lam_rel,
                                    gamma_ctx=kkt2_cfg.gamma_ctx,
                                    base_fingerprint_composite=str(base_fp.get("composite_sha256", "")),
                                    cache_dir=(
                                        Path(kkt2_cfg.cgen_cache_dir)
                                        if kkt2_cfg.cgen_cache_dir
                                        else default_cgen_cache_dir()
                                    ),
                                )
                            )
                        new_commit = compile_kkt2_commit(
                            model,
                            tok,
                            rule,
                            model_id=args.model,
                            cfg=kkt2_cfg,
                            base_fingerprint=base_fp,
                            c_inv_last=c_inv_session_cache.get(len(layers) - 1),
                            progress_cb=lambda m: print(f"    {c_dim}{m}{c_reset}", flush=True),
                        )
                    except (ValueError, CommitAdmissionError) as exc:
                        print(f"  [FAIL-CLOSED] Verification failed: {exc}; active weights unchanged.")
                        if bundle is not None:
                            bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                        else:
                            _restore_factory_w0()
                        return
                else:
                    print(
                        f"  [COMPILING span-experimental] {rec.id} via --backend span-experimental (opt-in AdamW)...",
                        flush=True,
                    )
                    span_cfg = SpanCompileConfig(
                        rank=int(getattr(args, "rank", 4)),
                        epochs=int(getattr(args, "epochs", 9)),
                        serving_dtype="bfloat16",
                        strict_admission=True,
                    )
                    try:
                        from gfn.span_commit import compile_span_commit

                        rule = receipt_to_span_rule(rec)
                        base_fp = (
                            next(iter(bundle.commits.values())).base_fingerprint
                            if (isinstance(bundle, BlockLedger) and bundle.commits)
                            else compute_base_fingerprint(model, tokenizer=tok, model_id=args.model)
                        )
                        new_commit = compile_span_commit(
                            model,
                            tok,
                            rule,
                            model_id=args.model,
                            cfg=span_cfg,
                            base_fingerprint=base_fp,
                            progress_cb=lambda m: print(f"    {c_dim}{m}{c_reset}", flush=True),
                        )
                    except (ValueError, CommitAdmissionError) as exc:
                        print(f"  [FAIL-CLOSED] Verification failed: {exc}; active weights unchanged.")
                        if bundle is not None:
                            bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                        else:
                            _restore_factory_w0()
                        return

                base_led = bundle if isinstance(bundle, BlockLedger) else BlockLedger()
                updated_led = base_led.add_commit(new_commit, replace_policy=True)
                receipts = cand_receipts
                if policies_yaml_path is not None:
                    policies_yaml_path.parent.mkdir(parents=True, exist_ok=True)
                    policies_yaml_path.write_bytes(staged_yaml.read_bytes())
                    print(f"  {c_green}Saved policy receipt:{c_reset} {policies_yaml_path.resolve()} (id={rec.id}, lifecycle={rec.lifecycle})")
                if bundle_dir_work is not None:
                    man_v2 = updated_led.export_peft(bundle_dir_work, include_objects=True)
                    save_policies_yaml(bundle_dir_work / "policies.yaml", receipts)
                    ad_mb = man_v2["adapter_bytes"] / (1024 * 1024)
                    print(
                        f"  {c_green}Saved v2 bundle:{c_reset}      {bundle_dir_work.resolve()} "
                        f"(adapter_model.safetensors {ad_mb:.2f} MB, r={man_v2['total_rank']}, "
                        f"vLLM --max-lora-rank {man_v2['min_vllm_max_lora_rank']})"
                    )
                bundle = updated_led
                bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                d_c = new_commit.diagnostics
                if use_kkt2:
                    s_info = d_c.get("solve", {}) if isinstance(d_c.get("solve"), dict) else {}
                    c_info = (
                        d_c.get("strict_all_vocab_bf16", {})
                        if isinstance(d_c.get("strict_all_vocab_bf16"), dict)
                        else {}
                    )
                    print(
                        f"  {c_green}[VERIFIED kkt2]{c_reset} Compiled {rec.id} ({d_c.get('compile_wall_s', '?')} s | "
                        f"0 backward | r={new_commit.rank} | kkt_res={s_info.get('kkt_res', '?')} | "
                        f"strict_bf16={c_info.get('strict_bf16_pass', '?')} | "
                        f"nkl={d_c.get('eval_neutral_kl', '?')})"
                    )
                else:
                    print(
                        f"  {c_green}[VERIFIED span-experimental]{c_reset} Compiled {rec.id} ({d_c.get('compile_wall_s', '?')} s | "
                        f"ce={d_c.get('eval_span_ce', '?')} | nkl={d_c.get('eval_neutral_kl', '?')})"
                    )
                print(f"  {c_dim}Capacity:{c_reset} {_capacity_line()}")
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
                details = "; ".join(
                    f"{p.get('id')}: {p.get('error') or p.get('reason') or p.get('status')}"
                    for p in scorecard.get("policies", [])
                    if p.get("status") not in ("compiled", "observed_no_op")
                )
                detail_sfx = f" ({details})" if details else ""
                print(f"  [FAIL-CLOSED] Verification failed ({scorecard.get('status')}){detail_sfx}; active weights unchanged.")
                if bundle is not None:
                    bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                else:
                    _restore_factory_w0()
                return

            receipts = cand_receipts
            if policies_yaml_path is not None:
                policies_yaml_path.parent.mkdir(parents=True, exist_ok=True)
                policies_yaml_path.write_bytes(staged_yaml.read_bytes())
                print(f"  {c_green}Saved policy receipt:{c_reset} {policies_yaml_path.resolve()} (id={rec.id}, lifecycle={rec.lifecycle})")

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
            if bundle_dir_work is not None:
                print(f"  {c_green}Saved v1 bundle:{c_reset}      {bundle_dir_work.resolve()}")
            print(
                f"  {c_green}[VERIFIED]{c_reset} Compiled {rec.id} ({scorecard['compile_wall_s']} s) | "
                f"unseen_phrasings={pol_rep.get('unseen_phrasing_hits', 'n/a')} | "
                f"guards={pol_rep.get('guard_preserve_hits', 'n/a')}"
            )
            print(f"  {c_dim}Capacity:{c_reset} {_capacity_line()}")

    while True:
        short_model = args.model.split("/")[-1]
        if replay_lines is not None:
            prompt_tag = f"{short_model}> "
            if replay_idx >= len(replay_lines):
                return 0
            line = replay_lines[replay_idx]
            replay_idx += 1
            print(f"{prompt_tag}{line}")
        else:
            n_act_p = len(bundle.active_rule_ids) if bundle is not None else 0
            n_turns = len(chat_history) // 2
            turn_sfx = f" | t={n_turns}" if (_is_v2_ledger_backend(active_backend) and n_turns > 0) else ""
            if pending_receipt is not None:
                badge = f"{c_yellow}[pending: {pending_receipt.id} — /apply or /cancel]{c_reset}"
            elif isinstance(bundle, BlockLedger) and n_act_p > 0:
                tot_rp = sum(c.rank for c in bundle.active_commits())
                badge = f"{c_green}[{n_act_p} active | r={tot_rp}{turn_sfx}]{c_reset}"
            elif n_act_p > 0:
                badge = f"{c_green}[{n_act_p} active{turn_sfx}]{c_reset}"
            else:
                badge = f"{c_dim}[W0{turn_sfx}]{c_reset}"
            prompt_tag = f"{c_bold}{short_model}{c_reset} {badge}> "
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
            print("  /pinch * -> <new>   Replace the ENTIRE last answer with <new> (full-answer knowledge edit)")
            print("  /pinch choose A|B   Confirm business scope when a package/flag diff is ambiguous")
            print("  /apply              Compile pending /pinch preview (alias for `/pinch apply`)")
            print("  /cancel             Discard a pending /pinch preview or scope choice")
            print("  /pinches | /log     List active & retired pinches, saved file paths, and rank/KL capacity")
            print("  /diff [prompt]      Compare factory W0 vs. active GFN adapter output side-by-side")
            print("  /clear | /new       Start a fresh multi-turn conversation thread (keeps active weights)")
            print("  /max-tokens [N]     Inspect or adjust max output tokens per reply (16..8192; default 512)")
            print("  /thinking [on|off]  Inspect or switch reasoning mode on toggle-capable models")
            print("  /blame [prompt]     Rank active commits by multi-layer counterfactual impact")
            print("  /revert <rule_id>   Retire one rule cold from disk (0 retraining)")
            print("  /status             Inspect model topology, backend, active pinches, & capacity")
            print("  /restore | /quit    Reset weights to factory W0 or exit Studio")
            continue
        if line == "/status":
            rsn_desc = "none"
            if harness.reasoning_spec is not None:
                mode_lbl = "on" if harness.is_thinking_active() else "off"
                tog_lbl = "toggleable" if harness.reasoning_spec.supports_thinking_off else "always-on"
                rsn_desc = f"{tog_lbl} (current={mode_lbl})"
            print(
                f"  Model:   {args.model} | backend={active_backend} | max_tokens={chat_max_tokens} | "
                f"topology={backbone.norm_topology} | layers={len(layers)} | reasoning={rsn_desc}"
            )
            _print_pinches_table()
            continue
        if line == "/max-tokens" or line.startswith("/max-tokens ") or line == "/max_tokens" or line.startswith("/max_tokens "):
            parts_mt = line.split()
            if len(parts_mt) == 1:
                print(f"  Max output tokens: {chat_max_tokens} (valid range: 16..8192). Use `/max-tokens <N>` to change.")
                continue
            try:
                new_mt = int(parts_mt[1])
            except ValueError:
                print("  Usage: /max-tokens <N>  (integer between 16 and 8192, e.g. `/max-tokens 1024`)")
                continue
            if not (16 <= new_mt <= 8192):
                print("  Max output tokens must be between 16 and 8192.")
                continue
            chat_max_tokens = new_mt
            print(f"  Updated max output tokens -> {chat_max_tokens}.")
            continue
        if line in ("/log", "/pinches"):
            _print_pinches_table()
            continue
        if line in ("/clear", "/new"):
            chat_history.clear()
            last_prompt = ""
            last_reply = ""
            last_full_reply = ""
            last_rendered_messages = ()
            pending_receipt = None
            pending_choices.clear()
            print("  Started a fresh conversation thread (active weights unchanged).")
            continue
        if line == "/cancel":
            if pending_receipt is None and not pending_choices:
                print("  No pending /pinch preview to cancel.")
            else:
                pending_receipt = None
                pending_choices.clear()
                print("  Cancelled pending /pinch preview.")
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
            has_arg = len(parts_d) > 1 and bool(parts_d[1].strip())
            q_diff = parts_d[1].strip() if has_arg else last_prompt
            if not q_diff:
                print("  Provide a prompt (`/diff <prompt>`) or ask a question in chat first.")
                continue
            if _is_v2_ledger_backend(active_backend):
                diff_msgs = (
                    [{"role": "user", "content": q_diff}]
                    if has_arg
                    else (
                        [{"role": r, "content": c} for r, c in last_rendered_messages]
                        if last_rendered_messages
                        else [{"role": "user", "content": q_diff}]
                    )
                )
                p_diff_ids = _encode_span_dialog(diff_msgs)
            else:
                p_diff_ids = harness.encode_prompt(q_diff)
            _restore_factory_w0()
            w0_raw, _ = _generate_chat_raw(p_diff_ids)
            w0_vis = _visible_reply_text(w0_raw)
            w0_line = w0_vis if "\n" in w0_vis else (harness.clean_first_line(w0_raw) or w0_vis)
            if bundle is None:
                print(f"  W0 (factory): {w0_line}")
                print("  GFN (active): <no active bundle; identical to W0>")
            else:
                bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                gfn_raw, _ = _generate_chat_raw(p_diff_ids)
                gfn_vis = _visible_reply_text(gfn_raw)
                gfn_line = gfn_vis if "\n" in gfn_vis else (harness.clean_first_line(gfn_raw) or gfn_vis)
                print(f"  W0  (factory): {w0_line}")
                print(f"  GFN (active):  {gfn_line}")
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
        if line in ("/pinch apply", "/apply"):
            if drift_read_only:
                print("  [READ-ONLY] /pinch is disabled under --allow-base-drift. Run `gfn rebase --onto <model>` first.")
                continue
            if pending_receipt is None:
                print("  No pending /pinch preview to apply. Run `/pinch <old> -> <new>` first.")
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
            print("  Run `/apply` (or `/pinch apply`) to save policies.yaml and verify, or `/cancel` to discard.")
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
                is_wild_pinch = parsed["old"].strip() in ("", "*")
                obs_for_pinch = last_full_reply if (is_wild_pinch and last_full_reply) else last_reply
                snap_msgs = (
                    last_rendered_messages
                    if (_is_v2_ledger_backend(active_backend) and len(last_rendered_messages) > 1)
                    else ()
                )
                prop = propose_pinch(
                    repro_prompt=last_prompt,
                    observed_reply=obs_for_pinch,
                    old_fragment=parsed["old"],
                    new_fragment=parsed["new"],
                    except_when=parsed["except_when"],
                    temporary=parsed["temporary"],
                    ticket=parsed["ticket"],
                    rule_id=parsed["id"],
                    scope_choice=parsed["scope_choice"],
                    repro_messages=snap_msgs,
                )
                if (
                    prop.status == "unsupported"
                    and not is_wild_pinch
                    and "\n" in last_full_reply
                ):
                    for cand_ln in last_full_reply.splitlines():
                        cln = cand_ln.strip()
                        if not cln or cln.startswith("```"):
                            continue
                        if cln.startswith("`") and cln.endswith("`") and len(cln) >= 2:
                            cln = cln[1:-1].strip()
                        cand_prop = propose_pinch(
                            repro_prompt=last_prompt,
                            observed_reply=cln,
                            old_fragment=parsed["old"],
                            new_fragment=parsed["new"],
                            except_when=parsed["except_when"],
                            temporary=parsed["temporary"],
                            ticket=parsed["ticket"],
                            rule_id=parsed["id"],
                            scope_choice=parsed["scope_choice"],
                            repro_messages=snap_msgs,
                        )
                        if cand_prop.status != "unsupported":
                            prop = cand_prop
                            break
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
            print(f"  {c_cyan}[PREVIEW]{c_reset} id={pending_receipt.id} | lifecycle={pending_receipt.lifecycle}")
            print(f"    scope: {pending_receipt.scope}")
            if pending_receipt.repro_messages:
                n_u_turns = sum(1 for r, _c in pending_receipt.repro_messages if r == "user")
                print(f"    context: bound to {n_u_turns} conversation turns (not the bare follow-up line alone)")
            obs_prev = pending_receipt.observed_before
            if len(obs_prev) > 160:
                obs_prev = obs_prev[:157] + "..."
            print(f"    diff:  {obs_prev!r} -> {pending_receipt.required_after!r}")
            if pending_receipt.except_when:
                print(f"    except_when: {pending_receipt.except_when}")
            if prop.sibling_preview:
                print(f"    guard_canary: {prop.sibling_preview[0]!r} -> {prop.sibling_preview[1]!r}")
            if parsed["apply_now"]:
                rec_now = pending_receipt
                pending_receipt = None
                _apply_receipt(rec_now)
            else:
                print("  Run `/apply` (or `/pinch apply`) to compile & save, or `/cancel` to discard.")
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
                print(f"  {c_green}Reverted {rid}{c_reset} from v2 BlockLedger (active={bundle.active_rule_ids}).")
                if bundle_dir_work is not None:
                    print(f"  {c_dim}Updated bundle:{c_reset} {bundle_dir_work.resolve()}")
                print(f"  {c_dim}Capacity:{c_reset} {_capacity_line()}")
            else:
                bundle, rep = bundle.revert_rules({rid}, persist_dir=bundle_dir_work)
                bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
                receipts = [r for r in receipts if r.id != rid]
                if policies_yaml_path is not None and policies_yaml_path.exists():
                    save_policies_yaml(policies_yaml_path, receipts)
                print(f"  {c_green}Reverted {rid}{c_reset} in {rep['kkt_compute_ms']} ms (KKT certified={rep['all_stages_kkt_certified']}).")
                if bundle_dir_work is not None:
                    print(f"  {c_dim}Updated bundle:{c_reset} {bundle_dir_work.resolve()}")
                print(f"  {c_dim}Capacity:{c_reset} {_capacity_line()}")
            continue
        if line.startswith("/blame"):
            if bundle is None:
                print("  No bundle loaded.")
                continue
            parts = line.split(maxsplit=1)
            has_arg_b = len(parts) > 1 and bool(parts[1].strip())
            q_txt = parts[1].strip() if has_arg_b else last_prompt
            if not q_txt:
                print("  Provide a prompt or ask a question first.")
                continue
            if isinstance(bundle, BlockLedger):
                b_msgs = (
                    [{"role": "user", "content": q_txt}]
                    if has_arg_b
                    else (
                        [{"role": r, "content": c} for r, c in last_rendered_messages]
                        if last_rendered_messages
                        else [{"role": "user", "content": q_txt}]
                    )
                )
                b_pids = _encode_span_dialog(b_msgs) if _is_v2_ledger_backend(active_backend) else None
                rep = bundle.blame_prompt(model, tok, harness, layers, w0_all, q_txt, dev, torch.bfloat16, prompt_ids=b_pids)
            else:
                rep = bundle.blame_prompt(model, tok, harness, layers, w0_all, q_txt, dev, torch.bfloat16)
            bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
            print(f"  Blamed rule: {rep['blamed_rule_id']} | top3={rep.get('top3')} ({rep.get('blame_ms')} ms)")
            continue
        if line.startswith("/"):
            print(f"  {c_red}Unknown Studio command:{c_reset} {line.split()[0]!r}. Type `/help` to list commands (last reply preserved).")
            continue

        last_prompt = line
        if bundle is not None:
            bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)
        else:
            _restore_factory_w0()
        if _is_v2_ledger_backend(active_backend):
            turn_msgs = [*chat_history, {"role": "user", "content": line}]
            p_ids = _encode_span_dialog(turn_msgs)
            last_rendered_messages = tuple((m["role"], m["content"]) for m in turn_msgs)
        else:
            p_ids = harness.encode_prompt(line)
            last_rendered_messages = (("user", line),)
        raw, used_cap = _generate_chat_raw(p_ids)
        vis_out = _visible_reply_text(raw)
        ans = harness.clean_first_line(raw)
        last_reply = ans
        last_full_reply = vis_out
        if _is_v2_ledger_backend(active_backend):
            chat_history.append({"role": "user", "content": line})
            chat_history.append({"role": "assistant", "content": vis_out})
            if len(chat_history) > 2 * max_history_turns:
                chat_history = chat_history[-(2 * max_history_turns) :]
        print(strip_special_suffix(raw, special_tokens=harness.special_stop_strings))
        if _was_truncated(raw, used_cap):
            print(f"  {c_dim}[truncated at {used_cap} tokens — run /max-tokens <N> to increase]{c_reset}")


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
        choices=("kkt2", "kkt", "span-experimental", "span"),
        default="kkt2",
        help=(
            "Compiler backend: 'kkt2' (default, zero-backprop universal Winner-Cone KKT + Relay KV-SubjectBind), "
            "'kkt' (v1 closed-form KKT), or 'span-experimental' (opt-in AdamW; 'span' is a deprecated alias)."
        ),
    )
    p_comp.add_argument("--max-rank", type=int, default=16, help="Max per-commit LoRA rank cap for `--backend kkt2` (default: 16)")
    p_comp.add_argument("--rank", type=int, default=4, help="Per-commit LoRA rank for `--backend span-experimental` (default: 4)")
    p_comp.add_argument("--epochs", type=int, default=9, help="Epochs per commit for `--backend span-experimental` (default: 9)")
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
    p_reb.add_argument(
        "--backend",
        choices=("auto", "kkt2", "kkt", "span-experimental", "span"),
        default="auto",
    )
    p_reb.add_argument("--max-rank", type=int, default=16)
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

    p_bl = sub.add_parser("blame", help="Run cold multi-layer counterfactual attribution on a prompt (v1 KKT or v2 KKT2/Span)")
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
    p_ch.add_argument(
        "--backend",
        choices=("auto", "kkt2", "kkt", "span-experimental", "span"),
        default="auto",
        help=(
            "Backend for /pinch: 'auto' (match existing bundle, or zero-backprop 'kkt2' when fresh), "
            "'kkt2', 'kkt', or 'span-experimental' (opt-in AdamW; 'span' is deprecated)."
        ),
    )
    p_ch.add_argument("--max-rank", type=int, default=16, help="Max per-commit LoRA rank cap for `--backend kkt2` (default: 16)")
    p_ch.add_argument("--rank", type=int, default=4, help="Per-commit LoRA rank for `--backend span-experimental` (default: 4)")
    p_ch.add_argument("--epochs", type=int, default=9, help="Epochs per commit for `--backend span-experimental` (default: 9)")
    p_ch.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum new tokens per chat reply in Studio (default: 512; adjustable live via /max-tokens <N>).",
    )
    p_ch.add_argument("--allow-base-drift", action="store_true", default=False)
    p_ch.add_argument("--strict-base", action="store_true", default=False)
    p_ch.add_argument("--full-check", action="store_true", default=False)
    p_ch.add_argument("--local-only", action="store_true", default=False)
    p_ch.set_defaults(func=_cmd_chat)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
