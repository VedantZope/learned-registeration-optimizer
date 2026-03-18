from pathlib import Path

import nibabel as nib
import torch

from lopt.data import TrajectoryDataset
from lopt.losses import ssd_loss
from lopt.models import UpdateNet
from lopt.registration import make_learned_update_rule, run_classical_registration
from lopt.trainers import finetune_with_unrolling, train_imitation
from lopt.transforms import warp_tensor


ROOT = Path("/mnt/rohit_data2/neurite-OASIS")


def _load_oasis_slice(case_id: str, filename: str) -> torch.Tensor:
    array = nib.load(str(ROOT / case_id / filename)).get_fdata().astype("float32")
    return torch.from_numpy(array)[None, None]


def _compute_dice_coefficient_onehot(mask_gt: torch.Tensor, mask_pred: torch.Tensor, labelmax: int) -> list[float]:
    """Port of the FireANTs one-hot Dice computation for small test use."""

    mask_gt_f = mask_gt.flatten(2)
    mask_pred_f = mask_pred.flatten(2)
    intersection = 2 * (mask_gt_f * mask_pred_f).sum(2)
    union = (mask_gt_f + mask_pred_f).sum(2)
    dice = (intersection / union).mean(0).tolist()
    assert len(dice) == labelmax
    return dice


def _mean_foreground_dice(fixed_seg: torch.Tensor, moved_seg: torch.Tensor, labelmax: int = 4) -> float:
    onehot_fixed = torch.stack([(fixed_seg == label).float().squeeze(1) for label in range(1, labelmax + 1)], dim=1)
    onehot_moved = torch.stack([(moved_seg == label).float().squeeze(1) for label in range(1, labelmax + 1)], dim=1)
    return float(sum(_compute_dice_coefficient_onehot(onehot_fixed, onehot_moved, labelmax)) / labelmax)


def test_powered_compositive_updates_hold_up_on_oasis_2d_slices() -> None:
    cases = [
        ("OASIS_OAS1_0001_MR1", "OASIS_OAS1_0002_MR1", 0),
        ("OASIS_OAS1_0003_MR1", "OASIS_OAS1_0004_MR1", 1),
    ]
    loss_ratios = []
    dice_deltas = []

    for fixed_id, moving_id, seed in cases:
        torch.manual_seed(seed)
        fixed = _load_oasis_slice(fixed_id, "slice_norm_2d.nii.gz")
        moving = _load_oasis_slice(moving_id, "slice_norm_2d.nii.gz")
        fixed_seg = _load_oasis_slice(fixed_id, "slice_seg4_2d.nii.gz")
        moving_seg = _load_oasis_slice(moving_id, "slice_seg4_2d.nii.gz")

        teacher = run_classical_registration(
            fixed,
            moving,
            scales=(1,),
            iterations_per_scale=(6,),
            step_size=0.8,
            log_trajectory=True,
        )
        dataset = TrajectoryDataset(teacher.trajectory)
        model = UpdateNet(in_channels=8, hidden_channels=16, out_channels=2, spatial_dims=2)
        train_imitation(model, dataset, epochs=10, batch_size=2, learning_rate=5e-3)
        finetune_with_unrolling(
            model,
            fixed,
            moving,
            epochs=10,
            learning_rate=1e-3,
            scales=(1,),
            iterations_per_scale=(6,),
        )

        learned_rule = make_learned_update_rule(model)
        standard = run_classical_registration(
            fixed,
            moving,
            scales=(1,),
            iterations_per_scale=(6,),
            update_rule=learned_rule,
        )
        reduced = run_classical_registration(
            fixed,
            moving,
            scales=(1,),
            iterations_per_scale=(3,),
            update_rule=learned_rule,
            update_power=2,
        )

        standard_loss = ssd_loss(fixed, standard.moved).item()
        reduced_loss = ssd_loss(fixed, reduced.moved).item()
        standard_seg = warp_tensor(moving_seg, standard.displacement, mode="nearest").round()
        reduced_seg = warp_tensor(moving_seg, reduced.displacement, mode="nearest").round()
        standard_dice = _mean_foreground_dice(fixed_seg, standard_seg)
        reduced_dice = _mean_foreground_dice(fixed_seg, reduced_seg)

        loss_ratios.append(reduced_loss / standard_loss)
        dice_deltas.append(reduced_dice - standard_dice)

    assert sum(loss_ratios) / len(loss_ratios) <= 1.1
    assert sum(dice_deltas) / len(dice_deltas) >= -0.01
