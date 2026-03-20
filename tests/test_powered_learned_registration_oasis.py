from pathlib import Path

import nibabel as nib
import torch
from torch import nn

from lopt.losses import ssd_loss
from lopt.registration import run_powered_learned_registration
from lopt.transforms import warp_tensor


ROOT = Path("/mnt/rohit_data2/neurite-OASIS")


def _load_oasis_slice(case_id: str, filename: str) -> torch.Tensor:
    array = nib.load(str(ROOT / case_id / filename)).get_fdata().astype("float32")
    return torch.from_numpy(array)[None, None]


def _compute_dice_coefficient_onehot(mask_gt: torch.Tensor, mask_pred: torch.Tensor, labelmax: int) -> list[float]:
    mask_gt_f = mask_gt.flatten(2)
    mask_pred_f = mask_pred.flatten(2)
    intersection = 2 * (mask_gt_f * mask_pred_f).sum(2)
    union = (mask_gt_f + mask_pred_f).sum(2)
    return (intersection / union).mean(0).tolist()


def _mean_foreground_dice(fixed_seg: torch.Tensor, moved_seg: torch.Tensor, labelmax: int = 4) -> float:
    onehot_fixed = torch.stack([(fixed_seg == label).float().squeeze(1) for label in range(1, labelmax + 1)], dim=1)
    onehot_moved = torch.stack([(moved_seg == label).float().squeeze(1) for label in range(1, labelmax + 1)], dim=1)
    return float(sum(_compute_dice_coefficient_onehot(onehot_fixed, onehot_moved, labelmax)) / labelmax)


class GradientStubNet(nn.Module):
    """Deterministic stand-in for the canonical N-track update model.

    This avoids pulling M-track imitation into the N3 evaluation. It simply maps
    the registration gradient channels to a scaled local update field and then
    lets the canonical powered compositive rollout handle amplification.
    """

    def __init__(self, scale: float = -0.05) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input layout from build_learned_update_inputs:
        # [fixed, moved, transform(xy), gradient(xy), scale, iteration]
        return self.scale * x[:, 4:6]


def test_canonical_powered_registration_improves_oasis_slices() -> None:
    cases = [
        ("OASIS_OAS1_0001_MR1", "OASIS_OAS1_0002_MR1"),
        ("OASIS_OAS1_0003_MR1", "OASIS_OAS1_0004_MR1"),
    ]
    model = GradientStubNet(scale=-0.05)
    loss_ratios = []
    dice_deltas = []

    for fixed_id, moving_id in cases:
        fixed = _load_oasis_slice(fixed_id, "slice_norm_2d.nii.gz")
        moving = _load_oasis_slice(moving_id, "slice_norm_2d.nii.gz")
        fixed_seg = _load_oasis_slice(fixed_id, "slice_seg4_2d.nii.gz")
        moving_seg = _load_oasis_slice(moving_id, "slice_seg4_2d.nii.gz")

        identity_loss = ssd_loss(fixed, moving).item()
        identity_dice = _mean_foreground_dice(fixed_seg, moving_seg)

        result = run_powered_learned_registration(
            fixed,
            moving,
            model=model,
            scales=(1,),
            iterations_per_scale=(2,),
            update_power=16,
            update_composition="recursive",
        )
        moved_seg = warp_tensor(moving_seg, result.displacement, mode="nearest").round()
        powered_loss = ssd_loss(fixed, result.moved).item()
        powered_dice = _mean_foreground_dice(fixed_seg, moved_seg)

        loss_ratios.append(powered_loss / identity_loss)
        dice_deltas.append(powered_dice - identity_dice)

    assert sum(loss_ratios) / len(loss_ratios) <= 0.6
    assert sum(dice_deltas) / len(dice_deltas) >= 0.1
