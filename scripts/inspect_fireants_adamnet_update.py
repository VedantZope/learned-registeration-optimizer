#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lopt.experiments.fireants_nes import DEFAULT_FIREANTS_REPO, DEFAULT_ROOT, _import_fireants, _scaling_and_squaring, build_model


def _tensor_stats(x: torch.Tensor) -> dict[str, float]:
    x = x.detach()
    return {
        "mean_abs": float(x.abs().mean().item()),
        "max_abs": float(x.abs().max().item()),
        "l2": float(torch.linalg.vector_norm(x).item()),
    }


def _first_step_state(
    *,
    root: Path,
    fireants_repo: Path,
    fixed_id: str,
    moving_id: str,
    device: str,
    scales: list[int],
    iterations: list[int],
    optimizer_lr: float,
    cc_kernel_size: int,
    smooth_grad_sigma: float,
    smooth_warp_sigma: float,
):
    BatchedImages, Image, GreedyRegistration = _import_fireants(fireants_repo)
    from fireants.losses.cc import gaussian_1d
    from fireants.utils.globals import MIN_IMG_SIZE
    from fireants.utils.imageutils import downsample
    from fireants.interpolator import fireants_interpolator

    fixed_image = BatchedImages(Image.load_file(str(root / fixed_id / "slice_norm_2d.nii.gz"), device=device))
    moving_image = BatchedImages(Image.load_file(str(root / moving_id / "slice_norm_2d.nii.gz"), device=device))
    registration = GreedyRegistration(
        scales=scales,
        iterations=iterations,
        fixed_images=fixed_image,
        moving_images=moving_image,
        deformation_type="compositive",
        optimizer="adam",
        optimizer_lr=optimizer_lr,
        cc_kernel_size=cc_kernel_size,
        smooth_grad_sigma=smooth_grad_sigma,
        smooth_warp_sigma=smooth_warp_sigma,
        progress_bar=False,
    )

    fixed_arrays = registration.fixed_images()
    moving_arrays = registration.moving_images()
    fixed_t2p = registration.fixed_images.get_torch2phy().to(registration.dtype)
    moving_p2t = registration.moving_images.get_phy2torch().to(registration.dtype)
    fixed_size = fixed_arrays.shape[2:]
    moving_size = moving_arrays.shape[2:]
    affine_map_init = (torch.matmul(moving_p2t, torch.matmul(registration.affine, fixed_t2p))[:, :-1]).contiguous().to(registration.dtype)

    scale = registration.scales[0]
    size_down = [max(int(s / scale), MIN_IMG_SIZE) for s in fixed_size]
    moving_size_down = [max(int(s / scale), MIN_IMG_SIZE) for s in moving_size]
    if registration.blur and scale > 1:
        sigmas = 0.5 * torch.tensor(
            [sz / szdown for sz, szdown in zip(fixed_size, size_down)],
            device=fixed_arrays.device,
            dtype=fixed_arrays.dtype,
        )
        gaussians = [gaussian_1d(s, truncated=2) for s in sigmas]
        fixed_image_down = registration._downsample_image_and_mask(
            fixed_arrays,
            size=size_down,
            mode=registration.fixed_images.interpolate_mode,
            gaussians=gaussians,
            align_corners=True,
        )
        moving_image_blur = registration._downsample_image_and_mask(
            moving_arrays,
            size=moving_size_down,
            mode=registration.moving_images.interpolate_mode,
            gaussians=gaussians,
            align_corners=True,
        )
    else:
        if scale > 1:
            fixed_image_down = F.interpolate(
                fixed_arrays, size=size_down, mode=registration.fixed_images.interpolate_mode, align_corners=True
            )
            moving_image_blur = F.interpolate(
                moving_arrays, size=moving_size_down, mode=registration.moving_images.interpolate_mode, align_corners=True
            )
        else:
            fixed_image_down = fixed_arrays
            moving_image_blur = moving_arrays

    registration.warp.set_size(size_down)
    registration.warp.set_zero_grad()
    warp_field = registration.warp.get_warp()
    moved_image = fireants_interpolator(
        moving_image_blur,
        affine=affine_map_init,
        grid=warp_field,
        mode="bilinear",
        align_corners=True,
        is_displacement=True,
    )
    loss = registration.loss_fn(moved_image, fixed_image_down)
    loss.backward()

    gradient = registration.warp.warp.grad.data
    return {
        "fixed": fixed_image_down,
        "moved": moved_image.detach(),
        "gradient": gradient.detach(),
        "loss": float(loss.item()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect first-step FireANTs updater magnitudes for AdamNet-like models.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fireants-repo", type=Path, default=DEFAULT_FIREANTS_REPO)
    parser.add_argument("--fixed-id", type=str, default="OASIS_OAS1_0001_MR1")
    parser.add_argument("--moving-id", type=str, default="OASIS_OAS1_0002_MR1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model-type", choices=["adam_net"], default="adam_net")
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--initial-scale", type=float, default=-0.05)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--optimizer-lr", type=float, default=0.5)
    parser.add_argument("--cc-kernel-size", type=int, default=7)
    parser.add_argument("--smooth-grad-sigma", type=float, default=1.0)
    parser.add_argument("--smooth-warp-sigma", type=float, default=0.5)
    parser.add_argument("--squaring-steps", type=int, default=4)
    parser.add_argument("--scales", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--iterations", type=int, nargs="+", default=[200, 100, 50])
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = build_model(
        args.model_type,
        args.hidden_channels,
        args.initial_scale,
    ).to(args.device)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location=args.device)
        model.load_state_dict(state)

    state = _first_step_state(
        root=args.root,
        fireants_repo=args.fireants_repo,
        fixed_id=args.fixed_id,
        moving_id=args.moving_id,
        device=args.device,
        scales=args.scales,
        iterations=args.iterations,
        optimizer_lr=args.optimizer_lr,
        cc_kernel_size=args.cc_kernel_size,
        smooth_grad_sigma=args.smooth_grad_sigma,
        smooth_warp_sigma=args.smooth_warp_sigma,
    )

    grad_cf = state["gradient"].permute(0, 3, 1, 2)
    if hasattr(model, "forward_components"):
        base, residual, output = model.forward_components(grad_cf, state["fixed"], state["moved"])
    else:
        base = torch.zeros_like(grad_cf)
        output = model(grad_cf, state["fixed"], state["moved"])
        residual = output

    output_last = output.permute(0, 2, 3, 1)
    composed_last = _scaling_and_squaring(output_last, args.squaring_steps)
    composed = composed_last.permute(0, 3, 1, 2)

    summary: dict[str, Any] = {
        "fixed_id": args.fixed_id,
        "moving_id": args.moving_id,
        "model_type": args.model_type,
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "squaring_steps": args.squaring_steps,
        "initial_loss": state["loss"],
        "gradient": _tensor_stats(grad_cf),
        "base_update": _tensor_stats(base),
        "residual_update": _tensor_stats(residual),
        "raw_output": _tensor_stats(output),
        "squared_output": _tensor_stats(composed),
        "residual_to_base_l2_ratio": float(
            torch.linalg.vector_norm(residual).item() / max(torch.linalg.vector_norm(base).item(), 1e-12)
        ),
        "output_to_grad_l2_ratio": float(
            torch.linalg.vector_norm(output).item() / max(torch.linalg.vector_norm(grad_cf).item(), 1e-12)
        ),
        "squared_to_raw_output_l2_ratio": float(
            torch.linalg.vector_norm(composed).item() / max(torch.linalg.vector_norm(output).item(), 1e-12)
        ),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.output is not None:
        args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
