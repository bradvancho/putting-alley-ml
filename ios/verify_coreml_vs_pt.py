#!/usr/bin/env python3
"""Compare a Core ML .mlpackage to an Ultralytics YOLO .pt (ground truth).

Use this after copying a Core ML export from your iOS project into this repo.
Mismatches in class count, input size, or output tensor inventory usually mean
wrong export, wrong file, or a different architecture — not minor numeric drift.

Usage:
  source .venv/bin/activate
  pip install -r requirements.txt   # includes coremltools
  python ios/verify_coreml_vs_pt.py \\
    --pt runs/detect/train2/weights/best.pt \\
    --mlpackage ios/BallDetector.mlpackage

If --mlpackage is omitted, only the .pt side is printed (for reference).
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import torch

try:
    import coremltools as ct
except ImportError as e:
    print("Missing coremltools. Run: pip install coremltools", file=sys.stderr)
    raise SystemExit(1) from e

from ultralytics import YOLO


def _parse_names_from_coreml_metadata(raw: str) -> dict[int, str] | None:
    """Parse '{0: 'a', 1: 'b'}' from Core ML userDefined 'names' string."""
    raw = raw.strip()
    if not raw:
        return None
    try:
        d = ast.literal_eval(raw)
        if isinstance(d, dict):
            return {int(k): str(v) for k, v in d.items()}
    except (SyntaxError, ValueError, TypeError):
        pass
    return None


def _collect_forward_shapes(module: torch.nn.Module, x: torch.Tensor):
    """Run forward and return list of (description, shape) for tensor outputs."""
    module.eval()
    out: list[tuple[str, tuple]] = []
    with torch.no_grad():
        y = module(x)
    if isinstance(y, torch.Tensor):
        out.append(("return", tuple(y.shape)))
    elif isinstance(y, (list, tuple)):
        for i, t in enumerate(y):
            if isinstance(t, torch.Tensor):
                out.append((f"return[{i}]", tuple(t.shape)))
            elif isinstance(t, dict):
                out.append((f"return[{i}]", ("<dict>", "training/aux metadata; ignored for shape check")))
    else:
        out.append(("return", (type(y).__name__,)))
    return out


def describe_pt(pt_path: Path, imgsz: int | None) -> dict:
    m = YOLO(str(pt_path))
    names = dict(m.names) if isinstance(m.names, dict) else {i: str(n) for i, n in enumerate(m.names)}
    nc = len(names)

    # Prefer checkpoint / trainer imgsz
    train_imgsz = imgsz
    if train_imgsz is None:
        ta = getattr(m, "model", None)
        args = getattr(ta, "args", None) if ta is not None else None
        if args is not None and getattr(args, "imgsz", None) is not None:
            train_imgsz = int(args.imgsz)
        else:
            ov = getattr(m, "overrides", None) or {}
            if isinstance(ov, dict) and ov.get("imgsz") is not None:
                train_imgsz = int(ov["imgsz"])
    if train_imgsz is None:
        train_imgsz = 640

    h = w = int(train_imgsz)
    dummy = torch.randn(1, 3, h, w)
    shapes = _collect_forward_shapes(m.model, dummy)

    return {
        "path": str(pt_path),
        "nc": nc,
        "names": names,
        "forward_imgsz": (h, w),
        "forward_output_shapes": shapes,
    }


def _shape_from_ml_multiarray_type(matype) -> list[str | int]:
    """Return a readable shape list from Core ML multiArrayType."""
    if matype is None:
        return []
    shape = list(getattr(matype, "shape", []) or [])
    # shape entries may be int or str (flexible)
    return shape


def describe_coreml(mlpackage_path: Path) -> dict:
    p = mlpackage_path.resolve()
    inner = p / "Data" / "com.apple.CoreML" / "model.mlmodel"
    if p.is_dir() and inner.is_file():
        load_path = str(inner)
    else:
        load_path = str(p)

    model = ct.models.MLModel(load_path)
    spec = model.get_spec()

    ud = {}
    if spec.description.metadata.userDefined:
        for k in spec.description.metadata.userDefined:
            ud[k] = spec.description.metadata.userDefined[k]

    names = _parse_names_from_coreml_metadata(ud.get("names", ""))
    short = spec.description.metadata.shortDescription or ""

    imgsz_hint = None
    m = ud.get("imgsz")
    if m:
        try:
            parsed = ast.literal_eval(m)
            if isinstance(parsed, (list, tuple)) and len(parsed) >= 2:
                imgsz_hint = (int(parsed[0]), int(parsed[1]))
        except (SyntaxError, ValueError, TypeError):
            pass

    inputs_info: list[dict] = []
    outputs_info: list[dict] = []

    for inp in spec.description.input:
        entry: dict = {"name": inp.name, "type": inp.type.WhichOneof("Type")}
        if inp.type.WhichOneof("Type") == "multiArrayType":
            entry["shape"] = _shape_from_ml_multiarray_type(inp.type.multiArrayType)
        elif inp.type.WhichOneof("Type") == "imageType":
            it = inp.type.imageType
            entry["width"] = it.width if it.width else None
            entry["height"] = it.height if it.height else None
            entry["color_space"] = str(it.colorSpace)
        inputs_info.append(entry)

    for out in spec.description.output:
        entry = {"name": out.name, "type": out.type.WhichOneof("Type")}
        if out.type.WhichOneof("Type") == "multiArrayType":
            entry["shape"] = _shape_from_ml_multiarray_type(out.type.multiArrayType)
        outputs_info.append(entry)

    return {
        "path": str(mlpackage_path),
        "shortDescription": short,
        "userDefined": ud,
        "names_from_metadata": names,
        "nc_from_metadata": len(names) if names else None,
        "imgsz_hint_from_metadata": imgsz_hint,
        "inputs": inputs_info,
        "outputs": outputs_info,
    }


def compare(pt: dict, cm: dict) -> list[str]:
    issues: list[str] = []

    nc_pt = pt["nc"]
    nc_cm = cm["nc_from_metadata"]
    if nc_cm is None:
        issues.append(
            "Core ML metadata has no parseable 'names' — cannot verify class count. "
            "Inspect userDefined in the model or re-export with Ultralytics preserving metadata."
        )
    elif nc_pt != nc_cm:
        issues.append(
            f"CLASS COUNT MISMATCH: .pt has nc={nc_pt}, Core ML metadata names imply nc={nc_cm}."
        )

    if nc_cm is not None and pt["names"] != cm["names_from_metadata"]:
        issues.append(
            f"CLASS NAMES MISMATCH:\n  pt:   {pt['names']}\n  coreml metadata: {cm['names_from_metadata']}"
        )

    # Input size: compare Core ML image input to pt forward size
    pt_hw = pt["forward_imgsz"]
    img_in = [i for i in cm["inputs"] if i.get("type") == "imageType"]
    if img_in:
        iw, ih = img_in[0].get("width"), img_in[0].get("height")
        if iw and ih and (iw, ih) != pt_hw:
            issues.append(
                f"INPUT SIZE MISMATCH: .pt forward uses {pt_hw[1]}x{pt_hw[0]} (HxW), "
                f"Core ML image input is {ih}x{iw}. Export imgsz should match training."
            )
    else:
        issues.append(
            "Core ML has no imageType input (unexpected for YOLO export). Check inputs manually."
        )

    if cm["imgsz_hint_from_metadata"]:
        meta = cm["imgsz_hint_from_metadata"]
        h, w = pt_hw
        if meta not in ((w, h), (h, w)):
            issues.append(
                f"Metadata imgsz {meta} may not match .pt forward spatial size (H,W)={pt_hw}."
            )

    # YOLOv8 detection head: [batch, 4 + nc, anchors] for a single merged output
    expected_c = 4 + nc_pt
    for o in cm["outputs"]:
        sh = o.get("shape")
        if not sh or len(sh) < 2:
            continue
        try:
            c = int(sh[1])
        except (TypeError, ValueError):
            continue
        if c != expected_c:
            issues.append(
                f"OUTPUT CHANNEL MISMATCH: Core ML tensor {o.get('name', '?')} has "
                f"shape {sh} (dim 1 = {c}). For this .pt, expect dim 1 = 4+nc = {expected_c} "
                f"(YOLOv8: 4 box + {nc_pt} class). Wrong export or wrong file."
            )

    # Output layout: if no static shapes, warn
    out_shapes = [o for o in cm["outputs"] if o.get("shape")]
    if not out_shapes:
        issues.append(
            "Core ML outputs have no static shapes in the spec — may be flexible. "
            "Inspect outputs in Xcode / Netron; compare to .pt forward list below."
        )

    return issues


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Core ML .mlpackage vs YOLO .pt")
    ap.add_argument("--pt", type=Path, default=Path("runs/detect/train2/weights/best.pt"), help="Ultralytics .pt checkpoint")
    ap.add_argument("--mlpackage", type=Path, default=None, help="Path to .mlpackage directory or .mlmodel")
    ap.add_argument("--imgsz", type=int, default=None, help="Override spatial size for .pt forward probe (default: from checkpoint or 640)")
    args = ap.parse_args()

    if not args.pt.is_file():
        print(f"Not found: {args.pt}", file=sys.stderr)
        raise SystemExit(2)

    print("=== Ultralytics .pt ===")
    pt = describe_pt(args.pt, args.imgsz)
    print(f"path:           {pt['path']}")
    print(f"nc:             {pt['nc']}")
    print(f"names:          {pt['names']}")
    print(f"forward (H,W): {pt['forward_imgsz']}")
    print("forward output tensor shapes (raw model):")
    for label, sh in pt["forward_output_shapes"]:
        print(f"  {label}: {sh}")

    if args.mlpackage is None:
        print("\n(No --mlpackage given; copy your iOS .mlpackage under ios/ and re-run with --mlpackage ios/YourModel.mlpackage)")
        return

    if not args.mlpackage.exists():
        print(f"\nNot found: {args.mlpackage}", file=sys.stderr)
        raise SystemExit(2)

    print("\n=== Core ML ===")
    cm = describe_coreml(args.mlpackage)
    print(f"path:            {cm['path']}")
    print(f"shortDescription: {cm['shortDescription'][:120]}..." if len(cm['shortDescription']) > 120 else f"shortDescription: {cm['shortDescription']}")
    print(f"nc (metadata):   {cm['nc_from_metadata']}")
    print(f"names (metadata): {cm['names_from_metadata']}")
    print(f"imgsz (metadata): {cm['imgsz_hint_from_metadata']}")
    print("inputs:")
    print(json.dumps(cm["inputs"], indent=2))
    print("outputs:")
    print(json.dumps(cm["outputs"], indent=2))

    print("\n=== Comparison ===")
    issues = compare(pt, cm)
    if not issues:
        print("No class-count / input-size issues detected from metadata and image input spec.")
        print("Still verify output tensor *roles* (boxes vs scores) in your Swift pipeline against this export.")
    else:
        for i, msg in enumerate(issues, 1):
            print(f"{i}. {msg}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
