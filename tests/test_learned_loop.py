import torch

from lopt.data import TrajectoryDataset, make_gaussian_blob_pair
from lopt.losses import ssd_loss
from lopt.models import UpdateNet
from lopt.registration import make_learned_update_rule, run_classical_registration
from lopt.trainers import train_imitation
from lopt.transforms import warp_tensor


def test_learned_compositive_update_can_replace_teacher_update_in_loop() -> None:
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
        epochs=80,
        batch_size=2,
        learning_rate=1e-2,
    )

    initial_loss = ssd_loss(fixed, warp_tensor(moving, torch.zeros(1, 16, 16, 2)))
    learned_result = run_classical_registration(
        fixed,
        moving,
        scales=(1,),
        iterations_per_scale=(6,),
        integrator_steps=3,
        update_rule=make_learned_update_rule(model),
    )

    teacher_final_loss = ssd_loss(fixed, teacher_result.moved)
    learned_final_loss = ssd_loss(fixed, learned_result.moved)

    assert learned_final_loss < initial_loss
    assert learned_result.records[-1].loss < learned_result.records[0].loss
    assert learned_final_loss <= 2.0 * teacher_final_loss
