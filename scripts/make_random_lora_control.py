#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "safetensors"]
# ///
"""Generate or verify an exact effective-ΔW-matched Haar random LoRA control.

For every paired LoRA module (``B = *.lora_B.weight [d_out, r]``,
``A = *.lora_A.weight [r, d_in]``) in ``<src>/adapter_model.safetensors``:
  - Reads ``r`` and ``lora_alpha`` from ``<src>/adapter_config.json``
    (``scale = lora_alpha / r``).
  - Performs reduced QR in ``float64`` and applies seeded Mezzadri-corrected
    Haar-orthonormal rotations ``Q_L`` and ``Q_R`` so BOTH individual factors
    (``B``, ``A``) AND the effective update ``ΔW = scale * (B @ A)`` preserve
    exact singular values, spectral norm, and Frobenius norm.
  - Verifies exact parity in ``float64`` plus ``O(d r^2)`` exact cosine
    similarity ``|cos(ΔW_orig, ΔW_rand)| < 0.15``.

Supports ``--dry-run`` (inspect metadata without loading weights) and
``--verify-only --serving-dtype {float32,bfloat16,float16}`` (verify an existing
control adapter at serving cast precision without modifying it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys
from typing import Any


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pair_lora_keys(tensors: dict[str, Any]) -> list[tuple[str, str, str]]:
    a_keys = sorted(k for k in tensors if ".lora_A." in k)
    b_keys = sorted(k for k in tensors if ".lora_B." in k)
    other_keys = sorted(set(tensors) - set(a_keys) - set(b_keys))
    if other_keys:
        raise ValueError(f"Unexpected non-LoRA keys in adapter_model.safetensors: {other_keys[:10]}")
    pairs: list[tuple[str, str, str]] = []
    b_set = set(b_keys)
    for ak in a_keys:
        bk = ak.replace(".lora_A.", ".lora_B.")
        if bk not in b_set:
            raise ValueError(f"Missing matching lora_B for {ak}")
        b_set.remove(bk)
        prefix = ak.split(".lora_A.")[0]
        pairs.append((prefix, ak, bk))
    if b_set:
        raise ValueError(f"Unpaired lora_B keys: {sorted(b_set)[:10]}")
    return pairs


def _measure_pair(
    torch: Any,
    a_orig: Any,
    b_orig: Any,
    a_ctrl: Any,
    b_ctrl: Any,
    scale: float,
    device: Any,
    cast_dtype: Any | None,
) -> dict[str, float]:
    a0 = a_orig.to(device=device, dtype=cast_dtype).to(dtype=torch.float64) if cast_dtype else a_orig.to(device=device, dtype=torch.float64)
    b0 = b_orig.to(device=device, dtype=cast_dtype).to(dtype=torch.float64) if cast_dtype else b_orig.to(device=device, dtype=torch.float64)
    a1 = a_ctrl.to(device=device, dtype=cast_dtype).to(dtype=torch.float64) if cast_dtype else a_ctrl.to(device=device, dtype=torch.float64)
    b1 = b_ctrl.to(device=device, dtype=cast_dtype).to(dtype=torch.float64) if cast_dtype else b_ctrl.to(device=device, dtype=torch.float64)

    bf0 = float(torch.linalg.norm(b0, ord="fro").item())
    bf1 = float(torch.linalg.norm(b1, ord="fro").item())
    bs0 = float(torch.linalg.svdvals(b0).max().item())
    bs1 = float(torch.linalg.svdvals(b1).max().item())

    af0 = float(torch.linalg.norm(a0, ord="fro").item())
    af1 = float(torch.linalg.norm(a1, ord="fro").item())
    as0 = float(torch.linalg.svdvals(a0).max().item())
    as1 = float(torch.linalg.svdvals(a1).max().item())

    _, rb0 = torch.linalg.qr(b0, mode="reduced")
    _, ra0 = torch.linalg.qr(a0.T, mode="reduced")
    sv0 = scale * torch.linalg.svdvals(rb0 @ ra0.T)

    _, rb1 = torch.linalg.qr(b1, mode="reduced")
    _, ra1 = torch.linalg.qr(a1.T, mode="reduced")
    sv1 = scale * torch.linalg.svdvals(rb1 @ ra1.T)

    dw_frob0 = float(torch.linalg.norm(sv0).item())
    dw_frob1 = float(torch.linalg.norm(sv1).item())
    dw_spec0 = float(sv0.max().item())
    dw_spec1 = float(sv1.max().item())

    inner = float(torch.sum((b0.T @ b1) * (a0 @ a1.T)).item()) * (scale**2)
    dw_cos = inner / max(dw_frob0 * dw_frob1, 1e-12)
    return {
        "b_frob_err": abs(bf1 - bf0) / max(bf0, 1e-12),
        "b_spec_err": abs(bs1 - bs0) / max(bs0, 1e-12),
        "a_frob_err": abs(af1 - af0) / max(af0, 1e-12),
        "a_spec_err": abs(as1 - as0) / max(as0, 1e-12),
        "dw_frob_orig": dw_frob0,
        "dw_spec_orig": dw_spec0,
        "dw_frob_err": abs(dw_frob1 - dw_frob0) / max(dw_frob0, 1e-12),
        "dw_spec_err": abs(dw_spec1 - dw_spec0) / max(dw_spec0, 1e-12),
        "dw_sv_err": float((sv1 - sv0).abs().max().item() / max(dw_spec0, 1e-12)),
        "dw_cos": dw_cos,
    }


def _random_orthonormal(torch: Any, rows: int, cols: int, gen: Any, device: Any) -> Any:
    g = torch.randn((rows, cols), generator=gen, device=device, dtype=torch.float64)
    q, r = torch.linalg.qr(g, mode="reduced")
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    return q * d.unsqueeze(0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=pathlib.Path, required=True, help="Source LoRA adapter directory.")
    ap.add_argument("--dst", type=pathlib.Path, required=True, help="Control LoRA adapter directory (output or verified input).")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed for Haar-orthonormal rotations.")
    ap.add_argument(
        "--serving-dtype",
        choices=("float32", "bfloat16", "float16"),
        default="float32",
        help="Dtype cast to evaluate in --verify-only mode (default: float32).",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing --dst adapter against --src without writing or modifying files.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config paths and print planned action without importing torch or loading weights.",
    )
    args = ap.parse_args()

    src = args.src
    dst = args.dst
    src_weights = src / "adapter_model.safetensors"
    cfg_path = src / "adapter_config.json"
    if not src.is_dir() or not src_weights.is_file() or not cfg_path.is_file():
        print(
            f"ERROR: --src must contain adapter_config.json and adapter_model.safetensors: {src}",
            file=sys.stderr,
        )
        return 2

    cfg = json.loads(cfg_path.read_text())
    r_cfg = int(cfg["r"])
    alpha_cfg = float(cfg["lora_alpha"])
    scale = alpha_cfg / r_cfg

    if args.verify_only and not (dst / "adapter_model.safetensors").is_file():
        print(f"ERROR: --verify-only requires existing {dst / 'adapter_model.safetensors'}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "mode": "verify_only" if args.verify_only else "generate",
                    "src": str(src),
                    "dst": str(dst),
                    "seed": args.seed,
                    "serving_dtype": args.serving_dtype,
                    "r": r_cfg,
                    "lora_alpha": alpha_cfg,
                    "scale": scale,
                    "source_size_bytes": src_weights.stat().st_size,
                },
                indent=2,
            )
        )
        return 0

    # Lazy import heavy ML deps so --help and --dry-run work in bare stdlib Python.
    import torch
    from safetensors.torch import load_file, save_file

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    src_tensors = load_file(str(src_weights), device="cpu")
    pairs = _pair_lora_keys(src_tensors)

    if args.verify_only:
        dst_weights = dst / "adapter_model.safetensors"
        ctrl_tensors = load_file(str(dst_weights), device="cpu")
        if set(src_tensors.keys()) != set(ctrl_tensors.keys()):
            print("ERROR: tensor key mismatch between --src and --dst", file=sys.stderr)
            return 1
        cast_dt = dtype_map[args.serving_dtype]
        tol = 1e-4 if args.serving_dtype == "float32" else 5e-2
        max_errs: dict[str, float] = {
            "max_b_frob_err": 0.0,
            "max_b_spec_err": 0.0,
            "max_a_frob_err": 0.0,
            "max_a_spec_err": 0.0,
            "max_dw_frob_err": 0.0,
            "max_dw_spec_err": 0.0,
            "max_dw_sv_err": 0.0,
            "max_dw_abs_cos": 0.0,
        }
        for prefix, ak, bk in pairs:
            m = _measure_pair(
                torch, src_tensors[ak], src_tensors[bk], ctrl_tensors[ak], ctrl_tensors[bk], scale, device, cast_dt
            )
            if m["dw_spec_orig"] > 1e-10:
                if m["dw_frob_err"] >= tol or m["dw_spec_err"] >= tol:
                    print(
                        f"ERROR: {prefix} ΔW error exceeds tol={tol} at {args.serving_dtype}: {m}",
                        file=sys.stderr,
                    )
                    return 1
            for k_out, k_in in (
                ("max_b_frob_err", "b_frob_err"),
                ("max_b_spec_err", "b_spec_err"),
                ("max_a_frob_err", "a_frob_err"),
                ("max_a_spec_err", "a_spec_err"),
                ("max_dw_frob_err", "dw_frob_err"),
                ("max_dw_spec_err", "dw_spec_err"),
                ("max_dw_sv_err", "dw_sv_err"),
            ):
                max_errs[k_out] = max(max_errs[k_out], m[k_in])
            max_errs["max_dw_abs_cos"] = max(max_errs["max_dw_abs_cos"], abs(m["dw_cos"]))
        report = {
            "mode": "verify_only",
            "status": "PARITY_OK",
            "serving_dtype": args.serving_dtype,
            "tolerance": tol,
            "device_used": str(device),
            "source_sha256": _sha256_file(src_weights),
            "control_sha256": _sha256_file(dst_weights),
            "n_modules": len(pairs),
            "r": r_cfg,
            "lora_alpha": alpha_cfg,
            "scale": scale,
            **max_errs,
        }
        print(json.dumps(report, indent=2))
        return 0

    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.name in ("adapter_model.safetensors", "control_manifest.json"):
            continue
        target = dst / item.name
        if item.is_file():
            shutil.copy2(item, target)
        elif item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)

    out_tensors: dict[str, Any] = {}
    stats: list[dict[str, Any]] = []
    max_b_frob_err = 0.0
    max_b_spec_err = 0.0
    max_a_frob_err = 0.0
    max_a_spec_err = 0.0
    max_dw_sv_err = 0.0
    max_dw_frob_err = 0.0
    max_dw_spec_err = 0.0
    max_dw_abs_cos = 0.0

    for idx, (prefix, ak, bk) in enumerate(pairs):
        a_orig = src_tensors[ak]
        b_orig = src_tensors[bk]
        if a_orig.ndim != 2 or b_orig.ndim != 2:
            raise ValueError(f"Expected 2D tensors for {prefix}")
        r_a, d_in = a_orig.shape
        d_out, r_b = b_orig.shape
        if r_a != r_cfg or r_b != r_cfg:
            raise ValueError(f"Rank mismatch on {prefix}: A={a_orig.shape} B={b_orig.shape} cfg_r={r_cfg}")

        a_f64 = a_orig.to(device=device, dtype=torch.float64)
        b_f64 = b_orig.to(device=device, dtype=torch.float64)
        _, r_b_mat = torch.linalg.qr(b_f64, mode="reduced")
        _, r_a_mat = torch.linalg.qr(a_f64.T, mode="reduced")

        gen_l = torch.Generator(device=device).manual_seed(args.seed + 2 * idx)
        gen_r = torch.Generator(device=device).manual_seed(args.seed + 2 * idx + 1)
        q_l = _random_orthonormal(torch, d_out, r_cfg, gen_l, device)
        q_r = _random_orthonormal(torch, d_in, r_cfg, gen_r, device)

        b_rand = (q_l @ r_b_mat).to(dtype=b_orig.dtype)
        a_rand = (q_r @ r_a_mat).T.to(dtype=a_orig.dtype)

        m = _measure_pair(torch, a_orig, b_orig, a_rand, b_rand, scale, device, None)
        if idx < 2:
            b_chk = b_rand.to(device=device, dtype=torch.float64)
            a_chk = a_rand.to(device=device, dtype=torch.float64)
            _, rb0 = torch.linalg.qr(b_f64, mode="reduced")
            _, ra0 = torch.linalg.qr(a_f64.T, mode="reduced")
            sv0 = scale * torch.linalg.svdvals(rb0 @ ra0.T)
            _, rb1 = torch.linalg.qr(b_chk, mode="reduced")
            _, ra1 = torch.linalg.qr(a_chk.T, mode="reduced")
            sv1 = scale * torch.linalg.svdvals(rb1 @ ra1.T)
            full_sv0 = scale * torch.linalg.svdvals(b_f64 @ a_f64)[:r_cfg]
            full_sv1 = scale * torch.linalg.svdvals(b_chk @ a_chk)[:r_cfg]
            full_err0 = float((full_sv0 - sv0).abs().max().item() / max(m["dw_spec_orig"], 1e-12))
            full_err1 = float((full_sv1 - sv1).abs().max().item() / max(m["dw_spec_orig"], 1e-12))
            if full_err0 >= 1e-4 or full_err1 >= 1e-4:
                raise RuntimeError(f"QR vs full ΔW mismatch on {prefix}: {full_err0}, {full_err1}")

        if m["dw_spec_orig"] > 1e-10:
            if (
                m["b_frob_err"] >= 1e-4
                or m["b_spec_err"] >= 1e-4
                or m["a_frob_err"] >= 1e-4
                or m["a_spec_err"] >= 1e-4
                or m["dw_frob_err"] >= 1e-4
                or m["dw_spec_err"] >= 1e-4
                or m["dw_sv_err"] >= 1e-4
                or abs(m["dw_cos"]) >= 0.15
            ):
                raise RuntimeError(f"Parity check failed on {prefix}: {m}")

        max_b_frob_err = max(max_b_frob_err, m["b_frob_err"])
        max_b_spec_err = max(max_b_spec_err, m["b_spec_err"])
        max_a_frob_err = max(max_a_frob_err, m["a_frob_err"])
        max_a_spec_err = max(max_a_spec_err, m["a_spec_err"])
        max_dw_sv_err = max(max_dw_sv_err, m["dw_sv_err"])
        max_dw_frob_err = max(max_dw_frob_err, m["dw_frob_err"])
        max_dw_spec_err = max(max_dw_spec_err, m["dw_spec_err"])
        max_dw_abs_cos = max(max_dw_abs_cos, abs(m["dw_cos"]))

        out_tensors[ak] = a_rand.cpu().contiguous()
        out_tensors[bk] = b_rand.cpu().contiguous()
        stats.append(
            {
                "module": prefix,
                "a_shape": list(a_orig.shape),
                "b_shape": list(b_orig.shape),
                "dtypes": [str(a_orig.dtype), str(b_orig.dtype)],
                "dw_frob_orig": round(m["dw_frob_orig"], 6),
                "dw_spec_orig": round(m["dw_spec_orig"], 6),
                "dw_frob_err": m["dw_frob_err"],
                "dw_spec_err": m["dw_spec_err"],
                "dw_sv_err": m["dw_sv_err"],
                "dw_cos": round(m["dw_cos"], 6),
            }
        )

    dst_weights = dst / "adapter_model.safetensors"
    save_file(out_tensors, str(dst_weights))

    manifest = {
        "kind": "exact_delta_w_and_factor_spectrum_matched_haar_random_lora_control",
        "source_dir": str(src),
        "source_safetensors_sha256": _sha256_file(src_weights),
        "output_dir": str(dst),
        "output_safetensors_sha256": _sha256_file(dst_weights),
        "seed": args.seed,
        "device_used": str(device),
        "r": r_cfg,
        "lora_alpha": alpha_cfg,
        "scale": scale,
        "n_modules": len(pairs),
        "n_tensors": len(out_tensors),
        "max_b_frob_err": max_b_frob_err,
        "max_b_spec_err": max_b_spec_err,
        "max_a_frob_err": max_a_frob_err,
        "max_a_spec_err": max_a_spec_err,
        "max_dw_frob_err": max_dw_frob_err,
        "max_dw_spec_err": max_dw_spec_err,
        "max_dw_sv_err": max_dw_sv_err,
        "max_dw_abs_cos": max_dw_abs_cos,
        "per_module": stats,
    }
    (dst / "control_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"PARITY_OK n_modules={len(pairs)} n_tensors={len(out_tensors)} scale={scale} "
        f"max_b_frob_err={max_b_frob_err:.2e} max_a_frob_err={max_a_frob_err:.2e} "
        f"max_dw_frob_err={max_dw_frob_err:.2e} max_dw_spec_err={max_dw_spec_err:.2e} "
        f"max_dw_sv_err={max_dw_sv_err:.2e} max_dw_abs_cos={max_dw_abs_cos:.4f} "
        f"sha256={manifest['output_safetensors_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
