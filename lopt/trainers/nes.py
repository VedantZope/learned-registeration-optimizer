from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable, List, Sequence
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
    from evotorch import Problem
    from evotorch.neuroevolution import NEProblem
except ImportError as exc:  # pragma: no cover - covered indirectly by env setup
    raise ImportError(
        "EvoTorch is required for the NES trainer. Install it in the `lopt` environment."
    ) from exc

try:  # pragma: no cover - optional dependency surface
    from tqdm.auto import trange
except Exception:  # pragma: no cover - tqdm is optional
    trange = None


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


def _train_nes_impl(
    model: nn.Module,
    *,
    evaluate_network: Callable[[nn.Module, int | None], torch.Tensor],
    epochs: int,
    population_size: int,
    sigma: float,
    learning_rate: float,
    preserve_incumbent: bool,
    record_trajectory: bool,
    show_progress: bool,
    num_actors: int | None,
    num_gpus_per_actor: float | int | None,
    update_power_for_epoch: Callable[[int], int] | None = None,
) -> List[NESEpochRecord]:
    trainable_parameters = _trainable_parameters(model)
    if not trainable_parameters:
        raise ValueError("train_nes requires at least one trainable parameter.")

    center_init = parameters_to_vector(trainable_parameters).detach().cpu()
    incumbent_reward = float(evaluate_network(model, None).item())
    problem = NEProblem(
        "max",
        model.to("cpu"),
        network_eval_func=lambda network: evaluate_network(network, None),
        initial_bounds=(-1e-5, 1e-5),
        device="cpu",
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
    epoch_iter = range(epochs)
    if show_progress and trange is not None:
        epoch_iter = trange(epochs, desc="NES epochs", leave=True)
    for epoch in epoch_iter:
        problem.network_eval_func = lambda network, current_epoch=epoch: evaluate_network(network, current_epoch)
        searcher.step()
        sampled_best_reward = float(searcher.status["pop_best_eval"])
        if sampled_best_reward > best_reward:
            best_reward = sampled_best_reward
            best_vector = searcher.status["pop_best"].values.detach().cpu().clone()
        center_vector = searcher.status["center"].detach().cpu().clone()
        if preserve_incumbent:
            selected_vector = best_vector.clone()
            selected_reward = best_reward
        else:
            selected_vector = center_vector
            selected_network = problem.parameterize_net(selected_vector)
            selected_reward = float(evaluate_network(selected_network, epoch).item())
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
        if show_progress:
            latest = history[-1]
            postfix = {
                "reward_mean": f"{latest.reward_mean:.6f}",
                "best_reward": f"{latest.best_reward:.6f}",
            }
            if update_power_for_epoch is not None:
                postfix["update_power"] = update_power_for_epoch(epoch)
            if trange is not None and hasattr(epoch_iter, "set_postfix"):
                epoch_iter.set_postfix(**postfix)
            else:
                extra = f" power={update_power_for_epoch(epoch)}" if update_power_for_epoch is not None else ""
                print(
                    f"[NES] epoch={epoch + 1}/{epochs}{extra} "
                    f"reward_mean={latest.reward_mean:.6f} "
                    f"best_reward={latest.best_reward:.6f}"
                )

    final_vector = best_vector if preserve_incumbent else selected_vector
    _load_parameter_vector(trainable_parameters, final_vector)
    return history


def train_nes_with_eval(
    model: nn.Module,
    *,
    evaluate_network: Callable[[nn.Module, int | None], torch.Tensor],
    epochs: int = 10,
    population_size: int = 8,
    sigma: float = 0.05,
    learning_rate: float = 0.1,
    num_actors: int | None = None,
    num_gpus_per_actor: float | int | None = None,
    preserve_incumbent: bool = True,
    record_trajectory: bool = False,
    show_progress: bool = False,
    update_power_for_epoch: Callable[[int], int] | None = None,
) -> List[NESEpochRecord]:
    """Train model parameters with EvoTorch SNES against a custom evaluator."""

    return _train_nes_impl(
        model,
        evaluate_network=evaluate_network,
        epochs=epochs,
        population_size=population_size,
        sigma=sigma,
        learning_rate=learning_rate,
        preserve_incumbent=preserve_incumbent,
        record_trajectory=record_trajectory,
        show_progress=show_progress,
        num_actors=num_actors,
        num_gpus_per_actor=num_gpus_per_actor,
        update_power_for_epoch=update_power_for_epoch,
    )


def train_nes_with_vector_eval(
    model: nn.Module,
    *,
    evaluate_vector: Callable[[torch.Tensor, int | None], torch.Tensor | float],
    epochs: int = 10,
    population_size: int = 8,
    sigma: float = 0.05,
    learning_rate: float = 0.1,
    num_actors: int | str | None = None,
    num_gpus_per_actor: float | int | str | None = None,
    preserve_incumbent: bool = True,
    record_trajectory: bool = False,
    show_progress: bool = False,
    use_cuda_eval: bool = False,
    update_power_for_epoch: Callable[[int], int] | None = None,
) -> List[NESEpochRecord]:
    """Train model parameters with EvoTorch SNES against a vector-valued evaluator."""

    trainable_parameters = _trainable_parameters(model)
    if not trainable_parameters:
        raise ValueError("train_nes_with_vector_eval requires at least one trainable parameter.")

    center_init = parameters_to_vector(trainable_parameters).detach().cpu()

    eval_state = {"epoch": None}

    def fitness(x):
        return evaluate_vector(x, eval_state["epoch"])

    if use_cuda_eval:
        try:
            from evotorch.decorators import on_cuda
        except Exception as exc:  # pragma: no cover - optional dependency surface
            raise ImportError("evotorch.decorators.on_cuda is required for GPU actor evaluation.") from exc
        fitness = on_cuda(fitness)

    incumbent_reward = float(torch.as_tensor(evaluate_vector(center_init, None)).item())
    reset_cache = getattr(evaluate_vector, "reset_cache", None)
    if callable(reset_cache):
        reset_cache()
    problem = Problem(
        "max",
        fitness,
        solution_length=int(center_init.numel()),
        initial_bounds=(-1e-5, 1e-5),
        device="cpu",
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
    epoch_iter = range(epochs)
    if show_progress and trange is not None:
        epoch_iter = trange(epochs, desc="NES epochs", leave=True)

    for epoch in epoch_iter:
        eval_state["epoch"] = epoch
        searcher.step()
        sampled_best_reward = float(searcher.status["pop_best_eval"])
        if sampled_best_reward > best_reward:
            best_reward = sampled_best_reward
            best_vector = searcher.status["pop_best"].values.detach().cpu().clone()
        center_vector = searcher.status["center"].detach().cpu().clone()
        if preserve_incumbent:
            selected_vector = best_vector.clone()
            selected_reward = best_reward
        else:
            selected_vector = center_vector
            selected_reward = float(torch.as_tensor(evaluate_vector(selected_vector, epoch)).item())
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
        if show_progress:
            latest = history[-1]
            postfix = {
                "reward_mean": f"{latest.reward_mean:.6f}",
                "best_reward": f"{latest.best_reward:.6f}",
            }
            if update_power_for_epoch is not None:
                postfix["update_power"] = update_power_for_epoch(epoch)
            if trange is not None and hasattr(epoch_iter, "set_postfix"):
                epoch_iter.set_postfix(**postfix)
            else:
                extra = f" power={update_power_for_epoch(epoch)}" if update_power_for_epoch is not None else ""
                print(
                    f"[NES] epoch={epoch + 1}/{epochs}{extra} "
                    f"reward_mean={latest.reward_mean:.6f} "
                    f"best_reward={latest.best_reward:.6f}"
                )

    final_vector = best_vector if preserve_incumbent else selected_vector
    _load_parameter_vector(trainable_parameters, final_vector)
    return history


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
    update_power_schedule: Sequence[int] | None = None,
    update_composition: str = "recursive",
    loss_fn: str = "mse",
    antithetic: bool = True,
    device: torch.device | str = "cpu",
    num_actors: int | None = None,
    num_gpus_per_actor: float | int | None = None,
    preserve_incumbent: bool = True,
    record_trajectory: bool = False,
    show_progress: bool = False,
) -> List[NESEpochRecord]:
    """Train model parameters with EvoTorch SNES on the canonical path."""

    del antithetic  # SNES manages its own sampling distribution internally.
    eval_device = torch.device(device)
    search_device = torch.device("cpu")
    model = model.to(eval_device)
    fixed = fixed.to(eval_device)
    moving = moving.to(eval_device)
    reward_loss_fn = get_loss_fn(loss_fn)
    if update_power_schedule is not None and len(update_power_schedule) == 0:
        raise ValueError("update_power_schedule must not be empty")

    def update_power_for_epoch(epoch: int) -> int:
        if update_power_schedule is None:
            return update_power
        index = min(epoch, len(update_power_schedule) - 1)
        return int(update_power_schedule[index])

    def evaluate_network(network: nn.Module, epoch: int | None = None) -> torch.Tensor:
        current_update_power = update_power if epoch is None else update_power_for_epoch(epoch)
        network = network.to(eval_device)
        result = run_powered_learned_registration(
            fixed,
            moving,
            model=network,
            scales=scales,
            iterations_per_scale=iterations_per_scale,
            update_power=current_update_power,
            update_composition=update_composition,
            loss_fn=loss_fn,
        )
        final_loss = reward_loss_fn(fixed, result.moved)
        return (-final_loss).to(search_device)
    return _train_nes_impl(
        model,
        evaluate_network=evaluate_network,
        epochs=epochs,
        population_size=population_size,
        sigma=sigma,
        learning_rate=learning_rate,
        preserve_incumbent=preserve_incumbent,
        record_trajectory=record_trajectory,
        show_progress=show_progress,
        num_actors=num_actors,
        num_gpus_per_actor=num_gpus_per_actor,
        update_power_for_epoch=update_power_for_epoch,
    )
