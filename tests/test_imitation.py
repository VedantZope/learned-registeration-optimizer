import torch

from lopt.data import TrajectoryDataset, make_gaussian_blob_pair
from lopt.models import UpdateNet
from lopt.registration import run_classical_registration
from lopt.trainers import train_imitation


def test_trajectory_dataset_shapes_match_2d_model() -> None:
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))
    result = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(3,),
        step_size=0.8,
        integrator_steps=3,
        log_trajectory=True,
    )
    dataset = TrajectoryDataset(result.trajectory)
    sample = dataset[0]

    assert sample["inputs"].shape == (8, 16, 16)
    assert sample["target"].shape == (2, 16, 16)


def test_imitation_trainer_can_overfit_tiny_teacher_update_field() -> None:
    torch.manual_seed(0)
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))
    result = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(6,),
        step_size=0.8,
        integrator_steps=3,
        log_trajectory=True,
    )
    dataset = TrajectoryDataset(result.trajectory)
    model = UpdateNet(in_channels=8, hidden_channels=16, out_channels=2, spatial_dims=2)
    history = train_imitation(
        model,
        dataset,
        epochs=80,
        batch_size=2,
        learning_rate=1e-2,
    )

    initial_loss = history[0].loss
    final_loss = history[-1].loss
    assert initial_loss > final_loss
    assert final_loss < 0.1 * initial_loss
    assert final_loss < 1e-3

    with torch.no_grad():
        batch_inputs = torch.stack([dataset[i]["inputs"] for i in range(len(dataset))], dim=0)
        batch_targets = torch.stack([dataset[i]["target"] for i in range(len(dataset))], dim=0)
        predictions = model(batch_inputs)

    mse = torch.mean((predictions - batch_targets) ** 2).item()
    mae = torch.mean(torch.abs(predictions - batch_targets)).item()
    max_abs_error = torch.max(torch.abs(predictions - batch_targets)).item()

    assert mse < 1e-3
    assert mae < 5e-3
    assert max_abs_error < 5e-2
