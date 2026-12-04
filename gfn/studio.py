"""NeuroGit-GFN Command-Line Interface & Interactive Weight Surgery Studio (`gfn.studio`)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from gfn.authoring import (
    PolicyReceipt,
    compile_policy_book,
    load_policies_yaml,
    parse_pinch_command,
    propose_pinch,
    save_policies_yaml,
)
from gfn.bundle import (
    GFNBundle,
    StageRecord,
    base_checkpoint_digest,
    export_merged_model_dir,
    sha256_file,
)
from gfn.compiler import CompilerConfig, PolicySpec, compile_policies
from gfn.harness import (
    DirectChatHarness,
    batched_greedy_generate,
    discover_backbone,
    load_causal_lm,
    strip_special_suffix,
)


def _cmd_compile(args: argparse.Namespace) -> int:
    pol_path = Path(args.policies)
    model, tok, dev = load_causal_lm(args.model, dtype=torch.bfloat16, local_only=args.local_only)
    harness = DirectChatHarness(tok, model, args.model)

    if pol_path.suffix.lower() in (".yaml", ".yml"):
        receipts = load_policies_yaml(pol_path)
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

    spec_data = json.loads(pol_path.read_text(encoding="utf-8"))
    policies = [PolicySpec(**row) for row in spec_data]
    bundle, meta = compile_policies(model, tok, harness, policies, dev, cfg=CompilerConfig())
    bytes_rep = bundle.save(Path(args.out_dir))
    print(json.dumps({"status": "compiled", "out_dir": str(args.out_dir), "meta": meta, "bytes": bytes_rep}, indent=2))
    return 0


def _refresh_lock(out_dir: Path, bundle: GFNBundle, lock: dict) -> None:
    lock.update(
        safetensors_sha256=sha256_file(out_dir / "adapter_model.safetensors"),
        ledger_sha256=sha256_file(out_dir / "gfn_ledger.npz"),
        active_rule_ids=bundle.active_rule_ids,
        ci_verification_passed=False,
    )
    source = out_dir / "policies.yaml"
    if source.exists():
        lock["policies_yaml_sha256"] = sha256_file(source)
    (out_dir / "bundle.lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")


def _cmd_revert(args: argparse.Namespace) -> int:
    bundle = GFNBundle.load(Path(args.bundle_dir))
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.bundle_dir)
    source = Path(args.bundle_dir) / "policies.yaml"
    source_bytes = source.read_bytes() if source.exists() else None
    lock_path = Path(args.bundle_dir) / "bundle.lock.json"
    lock_bytes = lock_path.read_bytes() if lock_path.exists() else None
    remove_set = set(args.rules)
    reverted, rep = bundle.revert_rules(remove_set, persist_dir=out_dir)
    if source_bytes is not None and out_dir != Path(args.bundle_dir):
        (out_dir / "policies.yaml").write_bytes(source_bytes)
    if args.policies:
        p_yaml = Path(args.policies)
        if p_yaml.exists():
            kept = [r for r in load_policies_yaml(p_yaml) if r.id not in remove_set]
            save_policies_yaml(p_yaml, kept)
    if lock_bytes is not None:
        _refresh_lock(out_dir, reverted, json.loads(lock_bytes))
    print(json.dumps({"status": "reverted", "out_dir": str(out_dir), "report": rep}, indent=2))
    return 0


def _cmd_check_base(args: argparse.Namespace) -> int:
    bundle = GFNBundle.load(Path(args.bundle_dir))
    model, tok, _ = load_causal_lm(args.model, dtype=torch.bfloat16, local_only=args.local_only)
    bundle.check_base(model, tok)
    print(json.dumps({"status": "matched", "base_weights_digest": bundle.base_weights_digest}))
    return 0


def _cmd_rebase(args: argparse.Namespace) -> int:
    bdir = Path(args.bundle_dir)
    bundle = GFNBundle.load(bdir)
    source = Path(args.policies) if args.policies else bdir / "policies.yaml"
    if not source.is_file():
        raise FileNotFoundError("Bundle has no policies.yaml; supply the original receipt with --policies.")
    lock_path = bdir / "bundle.lock.json"
    if not args.policies and lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("policies_yaml_sha256") != sha256_file(source):
            raise ValueError("Integrity check failed: policies.yaml SHA-256 mismatch")
    receipts = [r for r in load_policies_yaml(source) if r.id not in bundle.tombstoned_rule_ids]
    if not receipts:
        raise ValueError("No active policies to rebase.")
    if set(bundle.active_rule_ids) - {r.id for r in receipts}:
        raise ValueError("Policy source is missing active bundle rules.")
    out = Path(args.out_dir)
    if out.resolve() == bdir.resolve() or (out.exists() and any(out.iterdir())):
        raise ValueError("Rebase requires an empty output directory distinct from the source bundle.")
    model, tok, dev = load_causal_lm(args.onto, dtype=torch.bfloat16, local_only=args.local_only)
    harness = DirectChatHarness(tok, model, args.onto)
    with tempfile.TemporaryDirectory(prefix="gfn_rebase_") as tmp:
        root = Path(tmp)
        source_path = root / "policies.yaml"
        save_policies_yaml(source_path, receipts)
        staged = root / "bundle"
        scorecard = compile_policy_book(
            model, tok, harness, receipts, out_dir=staged, dev=dev, dtype=torch.bfloat16,
            policies_yaml_path=source_path, strict_verify=True, cfg=CompilerConfig(),
        )
        print(json.dumps(scorecard, indent=2))
        if not scorecard.get("passed", False):
            return 2
        if scorecard.get("status") == "observed_no_op":
            backbone = discover_backbone(model)
            layers = backbone.get_layers(model)
            weight = backbone.get_ffn_proj(layers[0]).weight
            d_out, d_in = weight.shape
            stage = StageRecord("no_op", 0, np.zeros((d_out, 1)), np.zeros((d_in, 1)), np.zeros(1),
                                [receipts[0].id], {}, {}, None)
            no_op_bundle = GFNBundle(
                model_id=args.onto, num_layers=len(layers), vocab_size=len(tok),
                rule_ids=[r.id for r in receipts], stages=[stage], module_prefix=backbone.layers_attr_path,
                ffn_rel_path=backbone.ffn_rel_path, base_weights_digest=base_checkpoint_digest(model, tok),
            )
            no_op_bundle.save(staged)
            lock = {
                "schema": "neurogit_gfn_policy_lock", "version": 1, "model_id": args.onto,
                "base_weights_digest": no_op_bundle.base_weights_digest, "num_layers": len(layers),
                "vocab_size": len(tok), "policies_yaml_sha256": sha256_file(source_path),
                "safetensors_sha256": sha256_file(staged / "adapter_model.safetensors"),
                "ledger_sha256": sha256_file(staged / "gfn_ledger.npz"),
                "active_rule_ids": no_op_bundle.active_rule_ids, "ci_verification_passed": True,
            }
            (staged / "bundle.lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
        out.mkdir(parents=True, exist_ok=True)
        for item in staged.iterdir():
            shutil.copyfile(item, out / item.name)
    return 0


def _cmd_blame(args: argparse.Namespace) -> int:
    bundle = GFNBundle.load(Path(args.bundle_dir))
    model_id = args.model or bundle.model_id
    model, tok, dev = load_causal_lm(model_id, dtype=torch.bfloat16, local_only=args.local_only)
    bundle.check_base(model, tok, allow_base_drift=args.allow_base_drift)
    harness = DirectChatHarness(tok, model, model_id)
    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)
    w0_cpu = {l_i: backbone.get_ffn_proj(layers[l_i]).weight.detach().cpu().clone() for l_i in bundle.edited_layers()}
    rep = bundle.blame_prompt(model, tok, harness, layers, w0_cpu, args.prompt, dev, torch.bfloat16)
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_export_merged(args: argparse.Namespace) -> int:
    model, tok, dev = load_causal_lm(args.model, dtype=torch.bfloat16, local_only=args.local_only)
    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)
    w0_all = {l_i: backbone.get_ffn_proj(layers[l_i]).weight.detach().cpu().clone() for l_i in range(len(layers))}
    prov = export_merged_model_dir(
        model,
        tok,
        layers,
        w0_all,
        bundle_dir=Path(args.bundle_dir),
        out_dir=Path(args.out_dir),
        dev=dev,
        dtype=torch.bfloat16,
        allow_base_drift=args.allow_base_drift,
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
    bundle: GFNBundle | None = None
    if bundle_dir_work and (bundle_dir_work / "gfn_manifest.json").exists():
        bundle = GFNBundle.load(bundle_dir_work, expected_model_id=args.model, expected_num_layers=len(layers))
        bundle.check_base(model, tok, allow_base_drift=getattr(args, "allow_base_drift", False))
        bundle.install_into_model(layers, w0_all, dev, torch.bfloat16)

    replay_lines: list[str] | None = None
    if args.replay:
        raw_lines = Path(args.replay).read_text(encoding="utf-8").splitlines()
        replay_lines = [ln.strip() for ln in raw_lines if ln.strip() and not ln.strip().startswith("#")]
    replay_idx = 0

    print(f"NeuroGit-GFN Studio | model={args.model} | device={dev}")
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

        with tempfile.TemporaryDirectory(prefix="gfn_studio_bundle_") as tmp_b:
            tmp_root = Path(tmp_b)
            staged_bdir = tmp_root / "staged_bundle"
            staged_yaml = tmp_root / "staged_policies.yaml"
            save_policies_yaml(staged_yaml, cand_receipts)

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
                        "policies.yaml",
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
                    "scorecard.json",
                    "bundle.lock.json",
                    "policies.yaml",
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
            with torch.no_grad():
                for l_i, w_c in w0_all.items():
                    backbone.get_ffn_proj(layers[l_i]).weight.copy_(w_c.to(torch.bfloat16).to(dev))
            bundle = None
            pending_receipt = None
            pending_choices.clear()
            print("  Restored model weights to factory W0 and cleared active bundle.")
            continue
        if line == "/pinch apply":
            if pending_receipt is None:
                print("  No pending /pinch preview to apply.")
                continue
            rec_use = pending_receipt
            pending_receipt = None
            _apply_receipt(rec_use)
            continue
        if line.startswith("/pinch choose "):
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
            try:
                parsed = parse_pinch_command(line)
            except ValueError as exc:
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
                print(f"  [UNSUPPORTED] {exc}")
                continue
            if prop.status in ("unsupported", "observed_no_op"):
                print(f"  [{prop.status.upper()}] {prop.message}")
                continue
            if prop.status == "needs_scope":
                pending_choices = {k: r for k, _desc, r in prop.scope_choices}
                print(f"  [NEEDS SCOPE] {prop.message}")
                for opt_k, opt_desc, _r in prop.scope_choices:
                    print(f"    [{opt_k}] {opt_desc}")
                print("  Confirm with `/pinch choose A` or `/pinch choose B`.")
                continue
            assert prop.receipt is not None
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
        if line.startswith("/revert "):
            if bundle is None:
                print("  No bundle loaded.")
                continue
            rid = line.split(maxsplit=1)[1].strip()
            bundle, rep = bundle.revert_rules({rid}, persist_dir=bundle_dir_work)
            if bundle_dir_work is not None:
                lock_path = bundle_dir_work / "bundle.lock.json"
                if lock_path.exists():
                    _refresh_lock(bundle_dir_work, bundle, json.loads(lock_path.read_text(encoding="utf-8")))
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
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_comp = sub.add_parser("compile", help="Compile policies.yaml (or JSON specs) into a verified PEFT + KKT bundle")
    p_comp.add_argument("--model", required=True)
    p_comp.add_argument("--policies", required=True)
    p_comp.add_argument("--out-dir", required=True)
    p_comp.add_argument("--verify", action="store_true", default=False, help="Fail closed if unseen CI checks fail")
    p_comp.add_argument("--local-only", action="store_true", default=False)
    p_comp.set_defaults(func=_cmd_compile)

    p_check = sub.add_parser("check-base", help="Verify a bundle against a checkpoint before serving")
    p_check.add_argument("--bundle", "--bundle-dir", dest="bundle_dir", required=True)
    p_check.add_argument("--model", required=True)
    p_check.add_argument("--local-only", action="store_true")
    p_check.set_defaults(func=_cmd_check_base)

    p_rebase = sub.add_parser("rebase", help="Recompile and verify portable policy receipts on a new checkpoint")
    p_rebase.add_argument("--bundle", "--bundle-dir", dest="bundle_dir", required=True)
    p_rebase.add_argument("--onto", required=True)
    p_rebase.add_argument("--out-dir", required=True)
    p_rebase.add_argument("--policies", default="", help="Original policy receipts for legacy bundles")
    p_rebase.add_argument("--verify", action="store_true", help="Verify unseen phrasings (always required)")
    p_rebase.add_argument("--local-only", action="store_true")
    p_rebase.set_defaults(func=_cmd_rebase)

    p_rev = sub.add_parser("revert", help="Surgically revert one or more policy IDs from a saved bundle on disk")
    p_rev.add_argument("--bundle-dir", required=True)
    p_rev.add_argument("--rules", nargs="+", required=True)
    p_rev.add_argument("--out-dir", default="")
    p_rev.add_argument("--policies", default="")
    p_rev.set_defaults(func=_cmd_revert)

    p_bl = sub.add_parser("blame", help="Run cold multi-layer counterfactual commit-ledger blame on a prompt")
    p_bl.add_argument("--bundle-dir", required=True)
    p_bl.add_argument("--prompt", required=True)
    p_bl.add_argument("--model", default="", help="Override the bundle's base checkpoint location")
    p_bl.add_argument("--allow-base-drift", action="store_true")
    p_bl.add_argument("--local-only", action="store_true", default=False)
    p_bl.set_defaults(func=_cmd_blame)

    p_exp = sub.add_parser("export-merged", help="Export merged .safetensors checkpoint for GGUF / full-model serving")
    p_exp.add_argument("--model", required=True)
    p_exp.add_argument("--bundle-dir", required=True)
    p_exp.add_argument("--out-dir", required=True)
    p_exp.add_argument("--allow-base-drift", action="store_true")
    p_exp.add_argument("--local-only", action="store_true", default=False)
    p_exp.set_defaults(func=_cmd_export_merged)

    p_ch = sub.add_parser("chat", help="Launch interactive Staging Weight Surgery Studio (/pinch -> GitOps PR)")
    p_ch.add_argument("--model", required=True)
    p_ch.add_argument("--bundle-dir", default="")
    p_ch.add_argument("--policies", default="")
    p_ch.add_argument("--replay", default="")
    p_ch.add_argument("--allow-base-drift", action="store_true")
    p_ch.add_argument("--local-only", action="store_true", default=False)
    p_ch.set_defaults(func=_cmd_chat)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
