"""Base-Checkpoint `W0` Cryptographic Fingerprinting & Zero-GPU Preflight (`gfn.fingerprint`).

Implements Issue #7 (`schema: "gfn-base-v1"`) with standards-aligned component digests shared
by both v1 KKT (`gfn.bundle`) and v2 Span (`gfn.block_ledger`) bundles:
  1. **RFC 8785 (JCS) Canonical JSON (`jcs_dumps`):**
     Deterministic key sorting (UTF-16 code-unit order) and shortest-roundtrip numeric encoding
     so `1e-05 == 0.00001` and `-0.0 == 0` across Python/transformers/JSON serializer versions.
  2. **Reshard-Invariant `weights_full` (`safetensors_logical_v1`):**
     Streams `.safetensors` tensor payloads directly via CPU `mmap` (<50 MB RAM, zero GPU VRAM,
     zero `AutoModelForCausalLM.from_pretrained`), ignoring shard splits, byte offsets, and
     `__metadata__`, while deduplicating tied `lm_head.weight` when identical to `embed_tokens`.
  3. **Fast Runtime `weights_probe` (`1d-full-2d-salted-bf16-v1`, ~15 ms):**
     Hashes 100% of 1D tensors plus deterministic salted element offsets across every 2D+ tensor
     in canonical `bfloat16` representation. Useful for fast interactive drift rejection; NEVER
     certified as equivalent to `weights_full`.
  4. **Raw On-Disk `model_config` (`hf-config-ondisk-jcs-v1`):**
     Parses raw on-disk `config.json` directly via RFC 8785 JCS (avoiding in-memory defaults),
     stripping only documented provenance and runtime-kernel keys.
  5. **Full `tokenizer` (`vocab-merges-special-template-v1`):**
     Binds complete token->ID vocabulary, ordered BPE merges, added/special tokens, and
     `chat_template` so same-size vocab swaps and merge-order edits are detected deterministically.
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

BASE_CHECKPOINT_SCHEMA = "gfn-base-v1"
WEIGHTS_FULL_SOURCE = "safetensors_logical_v1"
WEIGHTS_PROBE_ALGO = "1d-full-2d-salted-bf16-v1"
MODEL_CONFIG_ALGO = "hf-config-ondisk-jcs-v1"
TOKENIZER_ALGO = "vocab-merges-special-template-v1"

VOLATILE_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "_name_or_path",
        "_commit_hash",
        "transformers_version",
        "_attn_implementation",
        "_attn_implementation_autoset",
        "torch_dtype",
        "dtype",
    }
)

_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}

_ST_DTYPE_ELEM_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "F32": 4,
    "I64": 8,
    "F64": 8,
}

_PROBE_SAMPLES_PER_2D = 64
_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")


class BaseCheckpointDriftError(ValueError):
    """Raised when the loaded or inspected base checkpoint diverges from the bundle's `base_checkpoint`."""

    def __init__(
        self,
        message: str,
        *,
        mismatched_components: list[str] | None = None,
        expected: dict[str, Any] | None = None,
        actual: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.mismatched_components = list(mismatched_components or [])
        self.expected = dict(expected or {})
        self.actual = dict(actual or {})


def _jcs_escape_string(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def _jcs_format_number(val: int | float) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"RFC 8785 JCS forbids non-finite float value: {val!r}")
    if f == 0.0:
        return "0"
    # ECMAScript / RFC 8785 Section 3.2.2.3 shortest decimal roundtrip:
    # Fixed notation for 1e-6 <= |f| < 1e21, exponential notation otherwise.
    abs_f = abs(f)
    sign = "-" if f < 0 else ""
    rep = repr(abs_f)
    if "e" in rep or "E" in rep:
        mant, exp_s = rep.lower().split("e", 1)
        exp = int(exp_s)
        digits = mant.replace(".", "")
        if "." in mant:
            frac_len = len(mant.split(".", 1)[1])
        else:
            frac_len = 0
        # Real value is int(digits) * 10^(exp - frac_len)
        digits = digits.lstrip("0") or "0"
        digits_trimmed = digits.rstrip("0") or "0"
        k_exp = exp - frac_len + (len(digits) - len(digits_trimmed))
        n = len(digits_trimmed) + k_exp  # position of decimal point relative to first digit
    else:
        if "." in rep:
            int_p, frac_p = rep.split(".", 1)
            if int_p == "0":
                nz = len(frac_p) - len(frac_p.lstrip("0"))
                digits_trimmed = frac_p.lstrip("0").rstrip("0") or "0"
                n = -nz
            else:
                all_d = (int_p + frac_p).rstrip("0")
                digits_trimmed = all_d or "0"
                n = len(int_p)
        else:
            digits_trimmed = rep.rstrip("0") or "0"
            n = len(rep)

    k = len(digits_trimmed)
    if -6 < n <= 21:
        if k <= n:
            return sign + digits_trimmed + ("0" * (n - k))
        if n > 0:
            return sign + digits_trimmed[:n] + "." + digits_trimmed[n:]
        return sign + "0." + ("0" * (-n)) + digits_trimmed
    exp_val = n - 1
    exp_sign = "+" if exp_val >= 0 else "-"
    if k == 1:
        return f"{sign}{digits_trimmed}e{exp_sign}{abs(exp_val)}"
    return f"{sign}{digits_trimmed[0]}.{digits_trimmed[1:]}e{exp_sign}{abs(exp_val)}"


def jcs_dumps(obj: Any) -> str:
    """Serialize `obj` to RFC 8785 JSON Canonicalization Scheme (JCS) UTF-8 string."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int | float):
        return _jcs_format_number(obj)
    if isinstance(obj, str):
        return _jcs_escape_string(obj)
    if isinstance(obj, list | tuple):
        return "[" + ",".join(jcs_dumps(x) for x in obj) + "]"
    if isinstance(obj, dict):
        items = sorted(obj.items(), key=lambda kv: str(kv[0]).encode("utf-16-be"))
        return "{" + ",".join(f"{_jcs_escape_string(str(k))}:{jcs_dumps(v)}" for k, v in items) + "}"
    raise TypeError(f"Object of type {type(obj).__name__} is not JCS JSON-serializable.")


def jcs_sha256(obj: Any) -> str:
    return hashlib.sha256(jcs_dumps(obj).encode("utf-8")).hexdigest()


def _strip_volatile_config(cfg_obj: Any) -> Any:
    """Strip documented top-level volatile provenance/runtime keys ONLY (never nested quantization dtypes)."""
    if isinstance(cfg_obj, dict):
        return {
            str(k): v
            for k, v in cfg_obj.items()
            if str(k) not in VOLATILE_CONFIG_KEYS
        }
    return cfg_obj


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = fh.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header in {path}")
    header = json.loads(hdr_bytes.decode("utf-8"))
    return header, 8 + hdr_len


def _list_safetensors_shards(model_dir: Path) -> list[Path]:
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx_data.get("weight_map") or {}
        shard_names = sorted({str(v) for v in wmap.values()})
        shards = [model_dir / sn for sn in shard_names]
        for s in shards:
            if not s.exists():
                raise FileNotFoundError(f"Missing safetensors shard listed in index: {s}")
        return shards
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]
    found = sorted(p for p in model_dir.glob("*.safetensors") if not p.name.startswith("adapter_"))
    if found:
        return found
    raise FileNotFoundError(f"No base .safetensors files found in {model_dir}")


def _find_embed_name(names: list[str]) -> str | None:
    for cand in (
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "embed_tokens.weight",
        "transformer.wte.weight",
    ):
        if cand in names:
            return cand
    for nm in names:
        if nm.endswith("embed_tokens.weight"):
            return nm
    return None


def _salted_offsets(name: str, numel: int, n_samples: int = _PROBE_SAMPLES_PER_2D) -> list[int]:
    if numel <= 0:
        return []
    k = min(int(n_samples), int(numel))
    out: list[int] = []
    seen: set[int] = set()
    ctr = 0
    while len(out) < k:
        digest = hashlib.sha256(f"gfn-probe-v1|{name}|{ctr}".encode()).digest()
        ctr += 1
        for i in range(0, 32, 8):
            val = struct.unpack("<Q", digest[i : i + 8])[0] % numel
            if val not in seen:
                seen.add(val)
                out.append(int(val))
                if len(out) >= k:
                    break
    return sorted(out)


def _raw_bytes_to_bf16_bytes(raw: bytes, st_dtype: str) -> bytes:
    """Convert raw little-endian tensor bytes into canonical `bfloat16` little-endian bytes."""
    if st_dtype == "BF16":
        return raw
    if st_dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4")
        t = torch.from_numpy(arr.copy()).to(torch.bfloat16).contiguous()
        return t.view(torch.uint8).numpy().tobytes()
    if st_dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2")
        t = torch.from_numpy(arr.copy()).to(torch.bfloat16).contiguous()
        return t.view(torch.uint8).numpy().tobytes()
    if st_dtype == "F64":
        arr = np.frombuffer(raw, dtype="<f8")
        t = torch.from_numpy(arr.copy()).to(torch.bfloat16).contiguous()
        return t.view(torch.uint8).numpy().tobytes()
    return raw


def _read_mmap_slice(mm: mmap.mmap, data_start: int, off_lo: int, off_hi: int) -> bytes:
    return mm[data_start + off_lo : data_start + off_hi]


def _sha256_mmap_slice(mm: mmap.mmap, data_start: int, off_lo: int, off_hi: int, hasher: Any | None = None) -> str:
    h = hasher if hasher is not None else hashlib.sha256()
    pos = data_start + off_lo
    end = data_start + off_hi
    chunk_sz = 1 << 20
    while pos < end:
        nxt = min(pos + chunk_sz, end)
        h.update(mm[pos:nxt])
        pos = nxt
    return h.hexdigest() if hasher is None else ""


def _compute_weights_digests_from_dir(
    model_dir: Path,
    *,
    tie_word_embeddings: bool,
    compute_full: bool = True,
) -> tuple[str | None, str]:
    """Compute `(weights_full_sha256 | None, weights_probe_sha256)` via zero-GPU CPU `mmap`."""
    shards = _list_safetensors_shards(model_dir)
    entries: dict[str, tuple[Path, int, str, list[int], int, int]] = {}
    for sp in shards:
        hdr, data_start = _read_safetensors_header(sp)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            dt = str(meta["dtype"])
            shape = [int(x) for x in meta["shape"]]
            off_lo, off_hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            entries[name] = (sp, data_start, dt, shape, off_lo, off_hi)

    # Open each shard mmap once for low-memory streaming.
    fhs: dict[Path, Any] = {}
    mms: dict[Path, mmap.mmap] = {}
    try:
        for sp in shards:
            fh = sp.open("rb")
            fhs[sp] = fh
            mms[sp] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

        # Deduplicate tied `lm_head.weight` when identical to `embed_tokens.weight`.
        names = sorted(entries.keys())
        embed_nm = _find_embed_name(names)
        if tie_word_embeddings and "lm_head.weight" in entries and embed_nm is not None:
            sp_h, ds_h, dt_h, sh_h, lo_h, hi_h = entries["lm_head.weight"]
            sp_e, ds_e, dt_e, sh_e, lo_e, hi_e = entries[embed_nm]
            if dt_h == dt_e and sh_h == sh_e and (hi_h - lo_h) == (hi_e - lo_e):
                if _sha256_mmap_slice(mms[sp_h], ds_h, lo_h, hi_h) == _sha256_mmap_slice(mms[sp_e], ds_e, lo_e, hi_e):
                    del entries["lm_head.weight"]
                    names = sorted(entries.keys())

        h_full = hashlib.sha256() if compute_full else None
        h_probe = hashlib.sha256()

        for nm in names:
            sp, ds, dt, shape, lo, hi = entries[nm]
            byte_len = hi - lo
            shape_str = jcs_dumps(shape)
            if h_full is not None:
                h_full.update(f"T|{nm}|{dt}|{shape_str}|{byte_len}|".encode())
                _sha256_mmap_slice(mms[sp], ds, lo, hi, hasher=h_full)

            # Fast probe: 100% of 1D tensors or small tensors (numel <= 128) + 64 salted elements of 2D+ tensors in BF16.
            h_probe.update(f"P|{nm}|{shape_str}|".encode())
            ndim = len(shape)
            elem_b = _ST_DTYPE_ELEM_BYTES.get(dt)
            numel = (byte_len // elem_b) if elem_b is not None else 0
            if ndim <= 1 or (elem_b is not None and numel <= 128):
                raw = _read_mmap_slice(mms[sp], ds, lo, hi)
                h_probe.update(_raw_bytes_to_bf16_bytes(raw, dt))
            elif elem_b is not None:
                offs = _salted_offsets(nm, numel)
                mm = mms[sp]
                sampled = b"".join(mm[ds + lo + idx * elem_b : ds + lo + (idx + 1) * elem_b] for idx in offs)
                h_probe.update(_raw_bytes_to_bf16_bytes(sampled, dt))
            else:
                raw = _read_mmap_slice(mms[sp], ds, lo, min(hi, lo + 256))
                h_probe.update(raw)

        return (h_full.hexdigest() if h_full is not None else None), h_probe.hexdigest()
    finally:
        for mm in mms.values():
            mm.close()
        for fh in fhs.values():
            fh.close()


def _tensor_raw_le_bytes(t: torch.Tensor) -> bytes:
    cpu_t = t.detach().to("cpu").contiguous()
    return cpu_t.view(torch.uint8).numpy().tobytes()


def _compute_weights_digests_from_model(
    model: nn.Module,
    *,
    compute_full: bool = True,
) -> tuple[str | None, str]:
    """Compute `(weights_full_sha256 | None, weights_probe_sha256)` from the live `state_dict()` (parameters + persistent buffers)."""
    params: dict[str, torch.Tensor] = {}
    for name, p in model.state_dict().items():
        if "lora_" in name:
            raise ValueError(f"Refusing to fingerprint model with active adapter parameter: {name!r}")
        if isinstance(p, torch.Tensor):
            params[name] = p

    cfg = getattr(model, "config", None)
    tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
    names = sorted(params.keys())
    embed_nm = _find_embed_name(names)
    if tie_emb and "lm_head.weight" in params and embed_nm is not None:
        p_h, p_e = params["lm_head.weight"], params[embed_nm]
        if p_h.dtype == p_e.dtype and tuple(p_h.shape) == tuple(p_e.shape):
            if p_h.data_ptr() == p_e.data_ptr() or torch.equal(p_h.detach().cpu(), p_e.detach().cpu()):
                del params["lm_head.weight"]
                names = sorted(params.keys())

    h_full = hashlib.sha256() if compute_full else None
    h_probe = hashlib.sha256()

    for nm in names:
        p = params[nm]
        st_dt = _TORCH_TO_ST_DTYPE.get(p.dtype, str(p.dtype).replace("torch.", "").upper())
        shape = [int(x) for x in p.shape]
        shape_str = jcs_dumps(shape)
        if h_full is not None:
            raw_b = _tensor_raw_le_bytes(p)
            h_full.update(f"T|{nm}|{st_dt}|{shape_str}|{len(raw_b)}|".encode())
            h_full.update(raw_b)

        h_probe.update(f"P|{nm}|{shape_str}|".encode())
        if p.ndim <= 1 or p.numel() <= 128:
            bf = p.detach().to("cpu", dtype=torch.bfloat16).contiguous() if p.is_floating_point() else p.detach().to("cpu").contiguous()
            h_probe.update(bf.view(torch.uint8).numpy().tobytes())
        else:
            flat = p.detach().reshape(-1)
            offs = _salted_offsets(nm, int(flat.numel()))
            idx_t = torch.tensor(offs, dtype=torch.long, device=flat.device)
            vals = flat.index_select(0, idx_t)
            bf = vals.to("cpu", dtype=torch.bfloat16).contiguous() if vals.is_floating_point() else vals.to("cpu").contiguous()
            h_probe.update(bf.view(torch.uint8).numpy().tobytes())

    return (h_full.hexdigest() if h_full is not None else None), h_probe.hexdigest()


def compute_model_config_digest(
    *,
    model_dir: Path | None = None,
    model: nn.Module | None = None,
) -> tuple[str, str | None, bool]:
    """Return `(model_config_sha256, revision_or_none, tie_word_embeddings)` via raw on-disk JCS when available."""
    raw_cfg: dict[str, Any] | None = None
    revision: str | None = None
    if model_dir is not None and (Path(model_dir) / "config.json").exists():
        raw_cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    elif model is not None:
        cfg_obj = getattr(model, "config", None)
        if cfg_obj is not None:
            rev_attr = getattr(cfg_obj, "_commit_hash", None)
            if isinstance(rev_attr, str) and _HEX40_RE.match(rev_attr):
                revision = rev_attr
            if callable(getattr(cfg_obj, "to_dict", None)):
                raw_cfg = cfg_obj.to_dict()
            elif isinstance(cfg_obj, dict):
                raw_cfg = dict(cfg_obj)
    if raw_cfg is None:
        raw_cfg = {"model_class": type(model).__name__ if model is not None else "unknown"}

    if revision is None:
        rc = raw_cfg.get("_commit_hash")
        if isinstance(rc, str) and _HEX40_RE.match(rc):
            revision = rc
    tie_emb = bool(raw_cfg.get("tie_word_embeddings", False))
    cleaned = _strip_volatile_config(raw_cfg)
    return jcs_sha256(cleaned), revision, tie_emb


def _normalize_merges(raw_merges: Any) -> list[str]:
    out: list[str] = []
    if not isinstance(raw_merges, list):
        return out
    for m in raw_merges:
        if isinstance(m, list | tuple) and len(m) == 2:
            out.append(f"{m[0]} {m[1]}")
        else:
            out.append(str(m))
    return out


def compute_tokenizer_digest(
    *,
    model_dir: Path | None = None,
    tokenizer: Any | None = None,
) -> str:
    """Compute canonical RFC 8785 JCS digest binding full vocab, normalized BPE merges, pipeline, special tokens, & chat_template."""
    vocab: dict[str, int] = {}
    merges: list[str] = []
    added_tokens: list[dict[str, Any]] = []
    normalizer: Any = None
    pre_tokenizer: Any = None
    post_processor: Any = None
    special_map: dict[str, Any] = {}
    chat_template: Any = None
    present = False

    if model_dir is not None:
        mdir = Path(model_dir)
        tj_path = mdir / "tokenizer.json"
        tc_path = mdir / "tokenizer_config.json"
        if tj_path.exists():
            present = True
            tj = json.loads(tj_path.read_text(encoding="utf-8"))
            model_sec = tj.get("model") or {}
            if isinstance(model_sec.get("vocab"), dict):
                vocab = {str(k): int(v) for k, v in model_sec["vocab"].items()}
            elif isinstance(model_sec.get("vocab"), list):
                vocab = {str(entry[0]): idx for idx, entry in enumerate(model_sec["vocab"])}
            merges = _normalize_merges(model_sec.get("merges"))
            normalizer = tj.get("normalizer")
            pre_tokenizer = tj.get("pre_tokenizer")
            post_processor = tj.get("post_processor")
            for at in tj.get("added_tokens") or []:
                if isinstance(at, dict):
                    added_tokens.append(
                        {
                            "id": int(at.get("id", -1)),
                            "content": str(at.get("content", "")),
                            "special": bool(at.get("special", False)),
                        }
                    )
        if tc_path.exists():
            present = True
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
            chat_template = tc.get("chat_template")
            for sk in ("bos_token", "eos_token", "pad_token", "unk_token"):
                if sk in tc and tc[sk] is not None:
                    sv = tc[sk]
                    special_map[sk] = sv.get("content") if isinstance(sv, dict) else sv
            if not added_tokens and isinstance(tc.get("added_tokens_decoder"), dict):
                for tid, info in tc["added_tokens_decoder"].items():
                    if isinstance(info, dict):
                        added_tokens.append(
                            {
                                "id": int(tid),
                                "content": str(info.get("content", "")),
                                "special": bool(info.get("special", False)),
                            }
                        )
        ct_jinja = mdir / "chat_template.jinja"
        if chat_template is None and ct_jinja.exists():
            present = True
            chat_template = ct_jinja.read_text(encoding="utf-8")

    if not present and tokenizer is not None:
        present = True
        bt = getattr(tokenizer, "backend_tokenizer", None)
        if bt is not None and callable(getattr(bt, "to_str", None)):
            try:
                bt_json = json.loads(bt.to_str())
                m_sec = bt_json.get("model") or {}
                if isinstance(m_sec.get("vocab"), dict):
                    vocab = {str(k): int(v) for k, v in m_sec["vocab"].items()}
                elif isinstance(m_sec.get("vocab"), list):
                    vocab = {str(entry[0]): idx for idx, entry in enumerate(m_sec["vocab"])}
                merges = _normalize_merges(m_sec.get("merges"))
                normalizer = bt_json.get("normalizer")
                pre_tokenizer = bt_json.get("pre_tokenizer")
                post_processor = bt_json.get("post_processor")
                for at in bt_json.get("added_tokens") or []:
                    if isinstance(at, dict):
                        added_tokens.append(
                            {
                                "id": int(at.get("id", -1)),
                                "content": str(at.get("content", "")),
                                "special": bool(at.get("special", False)),
                            }
                        )
            except Exception:
                pass
        if not vocab and callable(getattr(tokenizer, "get_vocab", None)):
            vocab = {str(k): int(v) for k, v in tokenizer.get_vocab().items()}
        if not added_tokens:
            spec_toks = sorted(str(x) for x in (getattr(tokenizer, "all_special_tokens", None) or []))
            added_tokens = [{"content": s, "special": True} for s in spec_toks]
        for sk in ("bos_token", "eos_token", "pad_token", "unk_token"):
            sv = getattr(tokenizer, sk, None)
            if sv is not None:
                special_map[sk] = sv
        chat_template = getattr(tokenizer, "chat_template", None)

    added_tokens.sort(key=lambda d: (int(d.get("id", -1)), str(d.get("content", ""))))
    payload = {
        "present": present,
        "vocab": vocab,
        "merges": merges,
        "added_tokens": added_tokens,
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": post_processor,
        "special_tokens": special_map,
        "chat_template": chat_template,
    }
    return jcs_sha256(payload)


def resolve_checkpoint_dir(model_ref: str | Path, *, local_only: bool = False) -> Path | None:
    """Resolve a local directory or Hugging Face cache snapshot directory for `model_ref` without loading PyTorch."""
    p = Path(model_ref)
    if p.is_dir():
        return p.resolve()
    try:
        from huggingface_hub import snapshot_download

        snap = snapshot_download(
            repo_id=str(model_ref),
            local_files_only=bool(local_only),
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "special_tokens_map.json",
                "model.safetensors",
                "model.safetensors.index.json",
                "*.safetensors",
            ],
        )
        return Path(snap)
    except Exception:
        return None


def compute_base_checkpoint(
    *,
    model_dir: Path | None = None,
    model: nn.Module | None = None,
    tokenizer: Any | None = None,
    model_id: str = "",
    mode: str = "full",
) -> dict[str, Any]:
    """Build the canonical `gfn-base-v1` base-checkpoint fingerprint block.

    Supports BOTH:
      - Zero-GPU CPU `mmap` inspection (`model_dir` provided, `model=None`), and
      - Runtime model inspection (`model` provided; automatically uses on-disk `config.json` and
        `mmap` `weights_full` if `model_dir` or `model.config._name_or_path` resolves to a local directory).
    """
    if mode not in ("full", "probe"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'full' or 'probe'.")
    compute_full = mode == "full"

    eff_dir: Path | None = Path(model_dir) if model_dir is not None else None
    if eff_dir is None:
        cand_ref = getattr(getattr(model, "config", None), "_name_or_path", None) or model_id
        if isinstance(cand_ref, str) and cand_ref:
            if Path(cand_ref).is_dir():
                eff_dir = Path(cand_ref)
            else:
                eff_dir = resolve_checkpoint_dir(cand_ref, local_only=True)

    cfg_sha, revision, tie_emb = compute_model_config_digest(model_dir=eff_dir, model=model)
    tok_sha = compute_tokenizer_digest(model_dir=eff_dir, tokenizer=tokenizer)

    # Always hash live `model` weights when a loaded module is passed (so in-memory mutations cannot bypass drift checks!).
    if model is not None:
        w_full, w_probe = _compute_weights_digests_from_model(model, compute_full=compute_full)
    elif eff_dir is not None and (
        (eff_dir / "model.safetensors").exists()
        or (eff_dir / "model.safetensors.index.json").exists()
        or any(not p.name.startswith("adapter_") for p in eff_dir.glob("*.safetensors"))
    ):
        w_full, w_probe = _compute_weights_digests_from_dir(
            eff_dir, tie_word_embeddings=tie_emb, compute_full=compute_full
        )
    else:
        raise FileNotFoundError(f"Cannot compute weights digest: no safetensors checkpoint in {eff_dir} and model=None.")

    out: dict[str, Any] = {
        "schema": BASE_CHECKPOINT_SCHEMA,
        "model_id": str(model_id or (str(eff_dir) if eff_dir is not None else "")),
        "revision": revision,
        "weights_full": (
            {"source": WEIGHTS_FULL_SOURCE, "digest": {"sha256": w_full}} if w_full is not None else None
        ),
        "weights_probe": {"algo": WEIGHTS_PROBE_ALGO, "digest": {"sha256": w_probe}},
        "model_config": {"algo": MODEL_CONFIG_ALGO, "digest": {"sha256": cfg_sha}},
        "tokenizer": {"algo": TOKENIZER_ALGO, "digest": {"sha256": tok_sha}},
    }
    return out


def verify_base_checkpoint(
    expected: dict[str, Any] | None,
    actual: dict[str, Any],
    *,
    mode: str = "full",
    strict_legacy: bool = False,
) -> dict[str, Any]:
    """Compare `expected` (from bundle manifest) against `actual` (`gfn-base-v1`).

    Returns a structured verification report; raises `BaseCheckpointDriftError` on mismatch
    (or on legacy bundle without `base_checkpoint` when `strict_legacy=True`).
    """
    if mode not in ("full", "probe"):
        raise ValueError(f"Unsupported verification mode={mode!r}; expected 'full' or 'probe'.")
    if not expected:
        if strict_legacy:
            raise BaseCheckpointDriftError(
                "Legacy bundle has no `base_checkpoint` digest and `--strict` was requested. "
                "Recompile or run `gfn rebase --onto <model>` to bind a cryptographic base fingerprint.",
                mismatched_components=["legacy_missing_digest"],
                expected={},
                actual=actual,
            )
        return {
            "status": "unverified_legacy",
            "verified": False,
            "verification_mode": mode,
            "mismatched_components": [],
            "warning": "Legacy v1.0.6/v1.0.7 bundle lacks a `base_checkpoint` digest; continuing non-breaking.",
        }

    mismatched: list[str] = []
    if mode == "full":
        exp_wf = (expected.get("weights_full") or {}).get("digest", {}).get("sha256")
        act_wf = (actual.get("weights_full") or {}).get("digest", {}).get("sha256")
        if not exp_wf or not act_wf or exp_wf != act_wf:
            mismatched.append("weights_full")
    exp_wp = (expected.get("weights_probe") or {}).get("digest", {}).get("sha256")
    act_wp = (actual.get("weights_probe") or {}).get("digest", {}).get("sha256")
    if not exp_wp or not act_wp or exp_wp != act_wp:
        mismatched.append("weights_probe")

    exp_cfg = (expected.get("model_config") or {}).get("digest", {}).get("sha256")
    act_cfg = (actual.get("model_config") or {}).get("digest", {}).get("sha256")
    if not exp_cfg or not act_cfg or exp_cfg != act_cfg:
        mismatched.append("model_config")

    exp_tok = (expected.get("tokenizer") or {}).get("digest", {}).get("sha256")
    act_tok = (actual.get("tokenizer") or {}).get("digest", {}).get("sha256")
    if not exp_tok or not act_tok or exp_tok != act_tok:
        mismatched.append("tokenizer")

    if mismatched:
        raise BaseCheckpointDriftError(
            f"Base checkpoint drift detected in components {mismatched}. "
            "Run `gfn rebase --bundle-dir <bundle> --onto <new_model> --out-dir <rebased>` to recompile "
            "portable policies cleanly onto the new base weights.",
            mismatched_components=mismatched,
            expected=expected,
            actual=actual,
        )

    return {
        "status": "verified_full" if mode == "full" else "verified_probe",
        "verified": True,
        "verification_mode": mode,
        "mismatched_components": [],
    }


def detect_bundle_format(bundle_dir: Path) -> str:
    """Detect bundle manifest format (`'v1_kkt'` or `'v2_span'`); fail closed on mixed or missing manifests."""
    bdir = Path(bundle_dir)
    has_v1 = (bdir / "gfn_manifest.json").exists()
    has_v2 = (bdir / "gfn_block_manifest.json").exists()
    if has_v1 and has_v2:
        raise ValueError(
            f"Refusing mixed bundle directory containing both v1 (gfn_manifest.json) and v2 (gfn_block_manifest.json): {bdir}"
        )
    if has_v2:
        return "v2_span"
    if has_v1:
        return "v1_kkt"
    raise FileNotFoundError(f"No gfn_manifest.json or gfn_block_manifest.json found in {bdir}")


def read_bundle_base_checkpoint(bundle_dir: Path) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
    """Read `(bundle_format, base_checkpoint_or_none, raw_manifest)` from a v1 or v2 bundle directory."""
    bdir = Path(bundle_dir)
    fmt = detect_bundle_format(bdir)
    man_path = bdir / ("gfn_block_manifest.json" if fmt == "v2_span" else "gfn_manifest.json")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    return fmt, manifest.get("base_checkpoint"), manifest
