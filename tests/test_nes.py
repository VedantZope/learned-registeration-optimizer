import pickle
from pathlib import Path

import torch
from torch import nn

from lopt.experiments.fireants_nes import FireantsVectorEvaluator
from lopt.losses import ssd_loss
from lopt.models.legacy_update_net import ResidualUpdateNet, ScaleOnlyResidualNet
from lopt.registration import run_powered_learned_registration
from lopt.trainers import train_nes
from lopt.data import make_gaussian_blob_pair


class GradientScaleNet(nn.Module):
    def __init__(self, initial_scale: float = 0.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(initial_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x[:, 4:6]


def test_nes_improves_powered_registration_reward() -> None:
    torch.manual_seed(0)
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))
    model = GradientScaleNet(initial_scale=0.0)

    pre_result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_composition="recursive",
        loss_fn="mse",
    )
    pre_loss = ssd_loss(fixed, pre_result.moved).item()

    history = train_nes(
        model,
        fixed,
        moving,
        epochs=8,
        population_size=8,
        sigma=0.1,
        learning_rate=0.2,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_composition="recursive",
        loss_fn="mse",
    )

    post_result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_composition="recursive",
        loss_fn="mse",
    )
    post_loss = ssd_loss(fixed, post_result.moved).item()

    assert max(record.best_reward for record in history) > history[0].reward_mean
    assert post_loss < pre_loss


def test_residual_update_net_has_safe_gradient_aligned_initialization() -> None:
    torch.manual_seed(0)
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))
    model = ResidualUpdateNet(
        in_channels=8,
        hidden_channels=4,
        out_channels=2,
        spatial_dims=2,
        initial_scale=-0.05,
    )

    result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_composition="recursive",
        loss_fn="mse",
    )
    loss = ssd_loss(fixed, result.moved).item()
    identity = ssd_loss(fixed, moving).item()

    assert torch.allclose(model.residual_net.net[-1].weight, torch.zeros_like(model.residual_net.net[-1].weight))
    assert torch.allclose(model.residual_net.net[-1].bias, torch.zeros_like(model.residual_net.net[-1].bias))
    assert loss < identity


def test_residual_update_net_starts_with_zero_conv_residual() -> None:
    model = ResidualUpdateNet(
        in_channels=8,
        hidden_channels=4,
        out_channels=2,
        spatial_dims=2,
        initial_scale=-0.05,
    )

    dummy = torch.zeros(1, 8, 8, 8)
    out = model(dummy)
    assert torch.allclose(out, torch.zeros_like(out))


def test_nes_preserves_safe_incumbent_when_samples_are_worse() -> None:
    torch.manual_seed(0)
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))
    model = ResidualUpdateNet(
        in_channels=8,
        hidden_channels=4,
        out_channels=2,
        spatial_dims=2,
        initial_scale=-0.05,
    )

    pre_result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=16,
        update_composition="recursive",
        loss_fn="mse",
    )
    pre_loss = ssd_loss(fixed, pre_result.moved).item()

    history = train_nes(
        model,
        fixed,
        moving,
        epochs=2,
        population_size=4,
        sigma=0.5,
        learning_rate=0.1,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=16,
        update_composition="recursive",
        loss_fn="mse",
    )

    post_result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=16,
        update_composition="recursive",
        loss_fn="mse",
    )
    post_loss = ssd_loss(fixed, post_result.moved).item()

    assert history[0].best_reward >= history[0].reward_mean
    assert post_loss <= pre_loss + 1e-6


def test_scale_only_residual_net_can_be_optimized_with_nes() -> None:
    torch.manual_seed(0)
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))
    model = ScaleOnlyResidualNet(initial_scale=-0.05)

    pre_result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_composition="recursive",
        loss_fn="mse",
    )
    pre_loss = ssd_loss(fixed, pre_result.moved).item()
    pre_scale = float(model.base_scale.item())

    history = train_nes(
        model,
        fixed,
        moving,
        epochs=4,
        population_size=6,
        sigma=0.02,
        learning_rate=0.1,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_composition="recursive",
        loss_fn="mse",
    )

    post_result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_composition="recursive",
        loss_fn="mse",
    )
    post_loss = ssd_loss(fixed, post_result.moved).item()

    assert len(history) == 4
    assert float(model.base_scale.item()) != pre_scale
    assert post_loss <= pre_loss + 1e-6


def test_nes_can_follow_search_trajectory_without_incumbent_preservation() -> None:
    torch.manual_seed(0)
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))
    model = ScaleOnlyResidualNet(initial_scale=-0.05)

    history = train_nes(
        model,
        fixed,
        moving,
        epochs=3,
        population_size=4,
        sigma=0.01,
        learning_rate=0.1,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_composition="recursive",
        loss_fn="mse",
        preserve_incumbent=False,
        record_trajectory=True,
    )

    assert len(history) == 3
    assert all(record.selected_vector is not None for record in history)
    last_scale = float(model.base_scale.item())
    last_record_scale = float(history[-1].selected_vector[0].item())
    assert abs(last_scale - last_record_scale) < 1e-6


def test_fireants_vector_evaluator_drops_cached_state_when_pickled() -> None:
    evaluator = FireantsVectorEvaluator(
        root=Path("/tmp/oasis"),
        fireants_repo=Path("/tmp/fireants"),
        fixed_id="fixed",
        moving_id="moving",
        model_type="gradient_scale",
        hidden_channels=4,
        initial_scale=-0.05,
        device="cpu",
        scales=(4, 2, 1),
        iterations=(20, 20, 10),
        optimizer_lr=0.5,
        cc_kernel_size=7,
        smooth_grad_sigma=1.0,
        smooth_warp_sigma=0.5,
        squaring_steps=4,
    )
    evaluator._state["sentinel"] = object()

    restored = pickle.loads(pickle.dumps(evaluator))

    assert evaluator._state
    assert restored._state == {}


def test_nes_accepts_update_power_schedule() -> None:
    torch.manual_seed(0)
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))
    model = ScaleOnlyResidualNet(initial_scale=-0.05)

    history = train_nes(
        model,
        fixed,
        moving,
        epochs=3,
        population_size=4,
        sigma=0.01,
        learning_rate=0.1,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_power_schedule=(1, 2, 4),
        update_composition="recursive",
        loss_fn="mse",
    )

    assert len(history) == 3
