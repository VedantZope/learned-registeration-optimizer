import torch

from lopt.data import TrajectoryDataset, make_gaussian_blob_pair
from lopt.models import UpdateNet
from lopt.registration import (
    make_learned_update_rule,
    run_classical_registration,
    run_powered_learned_registration,
)
from lopt.trainers import train_imitation


def test_powered_learned_registration_runs_end_to_end() -> None:
    torch.manual_seed(0)
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))

    teacher_result = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(6,),
        step_size=0.8,
        log_trajectory=True,
    )
    dataset = TrajectoryDataset(teacher_result.trajectory)
    model = UpdateNet(in_channels=8, hidden_channels=16, out_channels=2, spatial_dims=2)
    train_imitation(
        model,
        dataset,
        epochs=20,
        batch_size=2,
        learning_rate=5e-3,
    )

    powered_result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=(1,),
        iterations_per_scale=(2,),
        update_power=4,
        update_composition="recursive",
    )
    reference_result = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(2,),
        update_rule=make_learned_update_rule(model),
        update_power=4,
        update_composition="recursive",
    )

    assert len(powered_result.records) == 2
    assert powered_result.records[0].update_norm > 0.0
    torch.testing.assert_close(powered_result.displacement, reference_result.displacement)
    torch.testing.assert_close(powered_result.moved, reference_result.moved)
