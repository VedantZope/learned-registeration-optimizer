import torch

from lopt.data import TrajectoryDataset, make_gaussian_blob_pair
from lopt.models import UpdateNet
from lopt.registration import make_learned_update_rule, run_classical_registration
from lopt.trainers import finetune_with_unrolling, train_imitation


def test_powered_compositive_updates_can_reduce_outer_iterations() -> None:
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
        epochs=10,
        batch_size=2,
        learning_rate=5e-3,
    )
    finetune_with_unrolling(
        model,
        fixed,
        moving,
        epochs=20,
        learning_rate=1e-3,
        scales=(1,),
        iterations_per_scale=(6,),
    )

    learned_rule = make_learned_update_rule(model)
    learned_standard = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(6,),
        update_rule=learned_rule,
    )
    learned_reduced = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(3,),
        update_rule=learned_rule,
        update_power=2,
    )

    standard_loss = torch.mean((fixed - learned_standard.moved) ** 2)
    reduced_loss = torch.mean((fixed - learned_reduced.moved) ** 2)

    assert len(learned_standard.records) == 6
    assert len(learned_reduced.records) == 3
    assert reduced_loss <= 3.0 * standard_loss
