import torch
import torch.serialization

from lopt.data import make_gaussian_blob_pair
from lopt.losses import ssd_loss
from lopt.registration import run_classical_registration
from lopt.transforms import warp_tensor


def test_classical_registration_reduces_loss_on_translated_blob() -> None:
    fixed, moving, _ = make_gaussian_blob_pair(size=32, translation=(0.12, -0.08))

    initial_displacement = torch.zeros(1, 32, 32, 2)
    initial_moved = warp_tensor(moving, initial_displacement)
    initial_loss = ssd_loss(fixed, initial_moved)

    result = run_classical_registration(
        fixed,
        moving,
        scales=(2, 1),
        iterations_per_scale=(20, 20),
        step_size=1.0,
        integrator_steps=4,
    )

    final_loss = ssd_loss(fixed, result.moved)
    assert len(result.records) == 40
    assert final_loss < initial_loss


def test_classical_registration_logs_positive_norms() -> None:
    fixed, moving, _ = make_gaussian_blob_pair(size=24, translation=(0.1, 0.0))
    result = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(10,),
        step_size=0.8,
        integrator_steps=3,
    )

    assert result.records
    assert result.records[0].gradient_norm > 0.0
    assert result.records[0].update_norm > 0.0


def test_classical_registration_can_log_teacher_trajectory(tmp_path) -> None:
    fixed, moving, _ = make_gaussian_blob_pair(size=20, translation=(0.08, -0.06))
    trajectory_path = tmp_path / "trajectory.pt"

    result = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(5,),
        step_size=0.8,
        integrator_steps=3,
        log_trajectory=True,
        trajectory_path=trajectory_path,
    )

    assert len(result.trajectory) == 5
    first = result.trajectory[0]
    assert first.fixed.shape == fixed.shape
    assert first.moved.shape == moving.shape
    assert first.transform.shape == (1, 20, 20, 2)
    assert first.gradient.shape == (1, 20, 20, 2)
    assert first.update.shape == (1, 20, 20, 2)
    assert trajectory_path.exists()

    payload = torch.load(trajectory_path)
    assert "samples" in payload
    assert len(payload["samples"]) == 5
    assert "update" in payload["samples"][0]


def test_classical_registration_accepts_named_loss_function() -> None:
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))
    result = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(3,),
        step_size=0.5,
        loss_fn="ncc",
    )
    assert len(result.records) == 3
