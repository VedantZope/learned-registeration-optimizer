import torch

from lopt.data import TrajectoryDataset, make_gaussian_blob_pair
from lopt.models import UpdateNet
from lopt.registration import run_classical_registration, run_unrolled_learned_registration
from lopt.trainers import finetune_with_unrolling, train_imitation


def test_unrolled_finetuning_improves_compositive_rollout_loss() -> None:
    torch.manual_seed(0)
    fixed, moving, _ = make_gaussian_blob_pair(size=16, translation=(0.08, -0.05))

    teacher_result = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(6,),
        step_size=0.8,
        integrator_steps=3,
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

    model.eval()
    with torch.enable_grad():
        pre_loss, _ = run_unrolled_learned_registration(
            fixed,
            moving,
            model=model,
            scales=(1,),
            iterations_per_scale=(6,),
            integrator_steps=3,
        )
    history = finetune_with_unrolling(
        model,
        fixed,
        moving,
        epochs=20,
        learning_rate=1e-3,
        scales=(1,),
        iterations_per_scale=(6,),
        integrator_steps=3,
    )
    model.eval()
    with torch.enable_grad():
        post_loss, _ = run_unrolled_learned_registration(
            fixed,
            moving,
            model=model,
            scales=(1,),
            iterations_per_scale=(6,),
            integrator_steps=3,
        )

    assert min(record.loss for record in history) < history[0].loss
    assert post_loss.item() < pre_loss.item()
