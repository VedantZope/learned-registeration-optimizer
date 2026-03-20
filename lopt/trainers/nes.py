from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import List, Sequence
import warnings

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from lopt.losses import get_loss_fn
from lopt.registration import run_powered_learned_registration

# EvoTorch pulls in matplotlib on import; force a writable cache dir first.
_mplconfigdir = Path("/tmp/matplotlib-lopt")
_mplconfigdir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mplconfigdir))
try:  # pragma: no cover - optional dependency surface
    from pyparsing.exceptions import PyparsingDeprecationWarning

    warnings.filterwarnings("ignore", category=PyparsingDeprecationWarning)
except Exception:
    pass

try:
    from evotorch.algorithms import SNES
    from evotorch.neuroevolution import NEProblem
except ImportError as exc:  # pragma: no cover - covered indirectly by env setup
    raise ImportError(
        "EvoTorch is required for the NES trainer. Install it in the `lopt` environment."
    ) from exc


@dataclass
class NESEpochRecord:
    epoch: int
    reward_mean: float
    reward_std: float
    best_reward: float
    selected_reward: float
    selected_vector: torch.Tensor | None = None


def _copy_model_state(target: nn.Module, source: nn.Module) -> None:
    target.load_state_dict(source.state_dict())


def _trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [param for param in model.parameters() if param.requires_grad]


def _load_parameter_vector(parameters: Sequence[nn.Parameter], vector: torch.Tensor) -> None:
    if not parameters:
        return
    vector_to_parameters(vector.to(parameters[0].device), parameters)


def train_nes(
    model: nn.Module,
    fixed: torch.Tensor,
    moving: torch.Tensor,
    *,
    epochs: int = 10,
    population_size: int = 8,
    sigma: float = 0.05,
    learning_rate: float = 0.1,
    scales: Sequence[int] = (1,),
    iterations_per_scale: Sequence[int] = (2,),
    update_power: int = 16,
    update_composition: str = "recursive",
    loss_fn: str = "mse",
    antithetic: bool = True,
    device: torch.device | str = "cpu",
    num_actors: int | None = None,
    num_gpus_per_actor: float | int | None = None,
    preserve_incumbent: bool = True,
    record_trajectory: bool = False,
) -> List[NESEpochRecord]:
    """Train model parameters with EvoTorch SNES on the canonical path."""

    del antithetic  # SNES manages its own sampling distribution internally.
    model = model.to(device)
    fixed = fixed.to(device)
    moving = moving.to(device)
    reward_loss_fn = get_loss_fn(loss_fn)
    trainable_parameters = _trainable_parameters(model)
    if not trainable_parameters:
        raise ValueError("train_nes requires at least one trainable parameter.")

    def evaluate_network(network: nn.Module) -> torch.Tensor:
        result = run_powered_learned_registration(
            fixed,
            moving,
            model=network,
            scales=scales,
            iterations_per_scale=iterations_per_scale,
            update_power=update_power,
            update_composition=update_composition,
            loss_fn=loss_fn,
        )
        final_loss = reward_loss_fn(fixed, result.moved)
        return -final_loss

    center_init = parameters_to_vector(trainable_parameters).detach().cpu()
    incumbent_reward = float(evaluate_network(model).item())
    problem = NEProblem(
        "max",
        model.cpu(),
        network_eval_func=evaluate_network,
        initial_bounds=(-1e-5, 1e-5),
        device=device,
        num_actors=num_actors,
        num_gpus_per_actor=num_gpus_per_actor,
    )
    searcher = SNES(
        problem,
        popsize=population_size,
        center_init=center_init,
        radius_init=sigma,
        center_learning_rate=learning_rate,
    )

    history: List[NESEpochRecord] = []
    best_reward = incumbent_reward
    best_vector = center_init.clone()
    selected_vector = center_init.clone()
    for epoch in range(epochs):
        searcher.step()
        sampled_best_reward = float(searcher.status["best_eval"])
        if sampled_best_reward > best_reward:
            best_reward = sampled_best_reward
            best_vector = searcher.status["best"].values.detach().cpu().clone()
        center_vector = searcher.status["center"].detach().cpu().clone()
        if preserve_incumbent:
            selected_vector = best_vector.clone()
            selected_reward = best_reward
        else:
            selected_vector = center_vector
            selected_network = problem.parameterize_net(selected_vector)
            selected_reward = float(evaluate_network(selected_network).item())
        history.append(
            NESEpochRecord(
                epoch=epoch,
                reward_mean=float(searcher.status["mean_eval"]),
                reward_std=float(torch.as_tensor(searcher.status["stdev"]).mean().item()),
                best_reward=best_reward,
                selected_reward=selected_reward,
                selected_vector=selected_vector.clone() if record_trajectory else None,
            )
        )

    final_vector = best_vector if preserve_incumbent else selected_vector
    _load_parameter_vector(trainable_parameters, final_vector)
    return history
