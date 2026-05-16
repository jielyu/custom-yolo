#!/usr/bin/env python3
"""Export trained YOLO model to ONNX format.

Supports DFL-based detection heads (YOLOv8/v10/v12). Exports with dynamic
batch size and applies DFL decode + sigmoid in the ONNX graph, producing
a single output tensor of shape (B, N_total, 4 + num_classes).

Usage:
    uv run python scripts/export.py \\
      --config configs/official_v12n.yaml \\
      --checkpoint checkpoints/yolov12n_coco/last.pt \\
      --output export/yolov12n.onnx

    uv run python scripts/export.py \\
      --config configs/official_v8n.yaml \\
      --checkpoint checkpoints/best.pt \\
      --simplify
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.model.builder import build_model_from_config


class ExportWrapper(nn.Module):
    """Wrap a YOLO model for ONNX export.

    Converts the model's dict-of-lists output (bbox_preds, cls_preds) into
    a single flat tensor (B, N_total, 4 + nc). Applies DFL decode, sigmoid
    activation, and box clipping inside the graph so the exported ONNX model
    produces ready-to-use detection outputs.

    All dynamic computations (anchor points, stride tensor, DFL projection
    vector) are pre-computed and stored as buffers for ONNX compatibility.
    """

    def __init__(self, model: nn.Module, imgsz=(640, 640), device="cpu"):
        super().__init__()
        self.model = model
        self.imgsz = imgsz

        # Extract head metadata
        head = model.head
        self.reg_max = getattr(head, "reg_max", 16)
        self.nc = getattr(head, "num_classes", 80)

        # Detect input channels from the model's first Conv2d layer
        self.in_channels = self._detect_in_channels(model)

        # Probe model with a dummy forward to determine detection scales
        self.model.eval()
        dummy = torch.zeros(1, self.in_channels, *imgsz, device=device)
        with torch.no_grad():
            outputs = self.model(dummy)

        bbox_preds = outputs.get("bbox_preds", [])
        cls_preds = outputs.get("cls_preds", [])  # noqa: F841 (used for sanity)
        self.num_scales = len(bbox_preds)

        if self.num_scales == 0:
            raise ValueError(
                "Model does not produce 'bbox_preds'/'cls_preds' outputs. "
                "Only DFL-based heads (YOLOv8/v10/v12) are supported for ONNX export."
            )

        # Determine strides from feature map shapes (square input assumed)
        feat_shapes = [(bp.shape[2], bp.shape[3]) for bp in bbox_preds]
        strides = tuple(imgsz[0] // h for h, _ in feat_shapes)

        # Pre-compute anchors and stride tensor as buffers
        anchor_points, stride_tensor = self._make_anchors(feat_shapes, strides)
        self.register_buffer("anchor_points", anchor_points)
        self.register_buffer("stride_tensor", stride_tensor)

        # Pre-compute DFL projection vector (avoids torch.arange in forward)
        proj = torch.arange(self.reg_max, dtype=torch.float32)
        self.register_buffer("proj", proj)

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_in_channels(model: nn.Module) -> int:
        """Walk modules to find the first Conv2d in_channels."""
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                return m.in_channels
        return 3  # fallback

    @staticmethod
    def _make_anchors(feats, strides, grid_cell_offset=0.5):
        """Generate anchor points (grid units) and stride tensor.

        Matches the logic in core.engine.loss.make_anchors, but
        implemented inline here so the export script is self-contained.
        """
        anchor_points, stride_tensor = [], []
        for i, (h, w) in enumerate(feats):
            stride = strides[i]
            sy = torch.arange(h, dtype=torch.float32) + grid_cell_offset
            sx = torch.arange(w, dtype=torch.float32) + grid_cell_offset
            sy, sx = torch.meshgrid(sy, sx, indexing="ij")
            anchor_points.append(
                torch.stack([sx.reshape(-1), sy.reshape(-1)], dim=-1)
            )
            stride_tensor.append(
                torch.full((h * w, 1), stride, dtype=torch.float32)
            )
        return torch.cat(anchor_points), torch.cat(stride_tensor)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x):
        outputs = self.model(x)
        bbox_preds = outputs["bbox_preds"]
        cls_preds = outputs["cls_preds"]
        B = x.shape[0]

        # Flatten each scale: (B, C, H, W) -> (B, H*W, C)
        all_bbox = []
        all_cls = []
        for bp, cp in zip(bbox_preds, cls_preds):
            _, _, H, W = bp.shape
            n = H * W
            bp_flat = bp.reshape(B, 4 * self.reg_max, n).permute(0, 2, 1)
            cp_flat = cp.reshape(B, self.nc, n).permute(0, 2, 1)
            all_bbox.append(bp_flat)
            all_cls.append(cp_flat)

        flat_bbox = torch.cat(all_bbox, dim=1)  # (B, N_total, 4*reg_max)
        flat_cls = torch.cat(all_cls, dim=1)  # (B, N_total, nc)
        N_total = flat_bbox.shape[1]

        # ---- DFL decode ----
        pred_distri = flat_bbox.reshape(B, N_total * 4, self.reg_max).softmax(dim=-1)
        pred_dist = (pred_distri * self.proj).sum(dim=-1).reshape(B, N_total, 4)

        # ---- dist2bbox (ONNX-compatible: index slice instead of chunk) ----
        lt = pred_dist[..., :2]  # (B, N, 2)
        rb = pred_dist[..., 2:]  # (B, N, 2)
        x1y1 = self.anchor_points - lt
        x2y2 = self.anchor_points + rb
        decoded_boxes = torch.cat([x1y1, x2y2], dim=-1)  # (B, N, 4) xyxy grid
        decoded_boxes = decoded_boxes * self.stride_tensor.view(1, -1, 1)  # → pixel

        # Clamp to image bounds (functional for ONNX)
        H_max, W_max = self.imgsz
        decoded_boxes = torch.clamp(decoded_boxes, 0.0, float(max(H_max, W_max)))

        # Sigmoid on class scores
        cls_scores = flat_cls.sigmoid()

        # Concatenate: (B, N_total, 4 + nc)
        return torch.cat([decoded_boxes, cls_scores], dim=-1)


# ======================================================================
# Main
# ======================================================================


def main():
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config file"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./export/model.onnx",
        help="Output ONNX file path (default: ./export/model.onnx)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs=2,
        default=[640, 640],
        help="Input image size as H W (default: 640 640)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Apply onnx-simplifier after export",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for export (default: cpu)",
    )
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"

    # ---- Load config ----
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    print(f"Loaded config from {args.config}")

    # ---- Build model ----
    print("Building model...")
    model = build_model_from_config(config)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {num_params:,}")

    # ---- Load checkpoint ----
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        sys.exit(1)

    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    epoch = checkpoint.get("epoch", "unknown")
    print(f"Loaded model from epoch {epoch}")

    # ---- Wrap for ONNX export ----
    imgsz = tuple(args.imgsz)
    export_model = ExportWrapper(model, imgsz=imgsz, device=device)
    export_model.to(device)
    export_model.eval()

    nc = export_model.nc
    n_anchors = export_model.anchor_points.shape[0]
    print(f"Detection head: nc={nc}, reg_max={export_model.reg_max}, "
          f"scales={export_model.num_scales}, anchors={n_anchors}")

    # ---- Create output directory ----
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # ---- Export to ONNX ----
    dummy_input = torch.randn(1, export_model.in_channels, *imgsz, device=device)

    print(f"Exporting to {args.output} (opset={args.opset}, "
          f"input_shape=(1,{export_model.in_channels},{imgsz[0]},{imgsz[1]}))...")
    torch.onnx.export(
        export_model,
        dummy_input,
        args.output,
        input_names=["images"],
        output_names=["output"],
        dynamic_axes={
            "images": {0: "batch"},
            "output": {0: "batch"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print("ONNX export complete!")

    # ---- Validate ONNX model ----
    try:
        import onnx

        onnx_model = onnx.load(args.output)
        onnx.checker.check_model(onnx_model)
        print("ONNX model is valid!")

        # Show dynamic batch info
        for inp in onnx_model.graph.input:
            dims = []
            for dim in inp.type.tensor_type.shape.dim:
                dims.append(
                    dim.dim_param if dim.dim_param else str(dim.dim_value)
                )
            print(f"  Input  '{inp.name}': shape=[{', '.join(dims)}]")
        for out in onnx_model.graph.output:
            dims = []
            for dim in out.type.tensor_type.shape.dim:
                dims.append(
                    dim.dim_param if dim.dim_param else str(dim.dim_value)
                )
            print(f"  Output '{out.name}': shape=[{', '.join(dims)}]")
    except ImportError:
        print("Note: Install 'onnx' to validate the exported model")

    # ---- Optional: simplify ----
    if args.simplify:
        try:
            import onnxsim

            print("Simplifying ONNX model...")
            sim_model, check = onnxsim.simplify(args.output)
            if check:
                import onnx as _onnx

                _onnx.save(sim_model, args.output)
                print("Simplification successful!")
            else:
                print("Simplification check failed, keeping original model")
        except ImportError:
            print("Note: Install 'onnxsim' to simplify the exported model")

    # ---- Accuracy check: PyTorch vs ONNX Runtime ----
    print("\nRunning accuracy check (PyTorch vs ONNX Runtime)...")
    try:
        import onnxruntime
        import numpy as np

        # PyTorch inference
        with torch.no_grad():
            torch_out = export_model(dummy_input).cpu().numpy()

        # ONNX Runtime inference
        session = onnxruntime.InferenceSession(
            args.output, providers=["CPUExecutionProvider"]
        )
        ort_out = session.run(None, {"images": dummy_input.cpu().numpy()})[0]

        # Compare
        abs_diff = np.abs(torch_out - ort_out)
        max_diff = float(np.max(abs_diff))
        mean_diff = float(np.mean(abs_diff))
        print(f"  Max difference:  {max_diff:.6e}")
        print(f"  Mean difference: {mean_diff:.6e}")
        if max_diff < 1e-3:
            print("  Accuracy check PASSED!")
        else:
            print("  Accuracy WARNING: difference > 1e-3, possible precision issue")
    except Exception as e:
        print(f"  Skipped: {e}")

    print(f"\nExported model saved to {args.output}")


if __name__ == "__main__":
    main()
