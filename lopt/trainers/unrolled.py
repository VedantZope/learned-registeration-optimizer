from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from typing import List, Sequence

import torch
from torch import nn

from lopt.registration.loop import run_unrolled_learned_registration


@dataclass
class UnrolledEpochRecord:
    epoch: int
    loss: float


def finetune_with_unrolling(
    model: nn.Module,
    fixed: torch.Tensor,
    moving: torch.Tensor,
    *,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    scales: Sequence[int] = (1,),
    iterations_per_scale: Sequence[int] = (6,),
    integrator_steps: int = 3,
    device: torch.device | str = "cpu",
) -> List[UnrolledEpochRecord]:
    """Fine-tune the learned updater on final rollout similarity loss."""

    model = model.to(device)
    fixed = fixed.to(device)
    moving = moving.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: List[UnrolledEpochRecord] = []
    best_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        final_loss, _ = run_unrolled_learned_registration(
            fixed,
            moving,
            model=model,
            scales=scales,
            iterations_per_scale=iterations_per_scale,
            integrator_steps=integrator_steps,
        )
        final_loss.backward()
        optimizer.step()
        loss_value = float(final_loss.detach().item())
        history.append(UnrolledEpochRecord(epoch=epoch, loss=loss_value))
        if loss_value < best_loss:
            best_loss = loss_value
            best_state = deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    return history
