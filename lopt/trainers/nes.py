from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
from torch import nn

from lopt.registration import run_powered_learned_registration


@dataclass
class NESEpochRecord:
    epoch: int
    reward_mean: float
    reward_std: float
    best_reward: float


def _flatten_parameters(model: nn.Module) -> tuple[torch.Tensor, list[tuple[str, torch.Size, int]]]:
    flat_parts: list[torch.Tensor] = []
    spec: list[tuple[str, torch.Size, int]] = []
    for name, parameter in model.named_parameters():
        flat = parameter.detach().reshape(-1).clone()
        flat_parts.append(flat)
        spec.append((name, parameter.shape, flat.numel()))
    if not flat_parts:
        raise ValueError("Model has no parameters to optimize")
    return torch.cat(flat_parts), spec


def _load_flat_parameters(model: nn.Module, flat: torch.Tensor, spec: list[tuple[str, torch.Size, int]]) -> None:
    state_dict = model.state_dict()
    offset = 0
    for name, shape, numel in spec:
        state_dict[name] = flat[offset : offset + numel].view(shape).to(state_dict[name])
        offset += numel
    model.load_state_dict(state_dict)


def _evaluate_reward(
    model: nn.Module,
    fixed: torch.Tensor,
    moving: torch.Tensor,
    *,
    scales: Sequence[int],
    iterations_per_scale: Sequence[int],
    update_power: int,
    update_composition: str,
    loss_fn: str,
) -> float:
    result = run_powered_learned_registration(
        fixed,
        moving,
        model=model,
        scales=scales,
        iterations_per_scale=iterations_per_scale,
        update_power=update_power,
        update_composition=update_composition,
        loss_fn=loss_fn,
    )
    final_loss = result.records[-1].loss if result.records else float("inf")
    return -final_loss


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
) -> List[NESEpochRecord]:
    """Train model parameters with a minimal NES loop on the canonical path."""

    if population_size < 2:
        raise ValueError("population_size must be at least 2")
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    model = model.to(device)
    fixed = fixed.to(device)
    moving = moving.to(device)
    theta, spec = _flatten_parameters(model)
    theta = theta.to(device)
    history: List[NESEpochRecord] = []
    best_reward = float("-inf")
    best_theta = theta.clone()

    for epoch in range(epochs):
        perturbations: list[torch.Tensor] = []
        rewards: list[float] = []

        samples_needed = population_size
        while len(perturbations) < samples_needed:
            eps = torch.randn_like(theta)
            perturbations.append(eps)
            if antithetic and len(perturbations) < samples_needed:
                perturbations.append(-eps)

        perturbations = perturbations[:samples_needed]

        for eps in perturbations:
            candidate = theta + sigma * eps
            _load_flat_parameters(model, candidate, spec)
            reward = _evaluate_reward(
                model,
                fixed,
                moving,
                scales=scales,
                iterations_per_scale=iterations_per_scale,
                update_power=update_power,
                update_composition=update_composition,
                loss_fn=loss_fn,
            )
            rewards.append(reward)

        rewards_tensor = torch.tensor(rewards, device=device, dtype=theta.dtype)
        reward_mean = rewards_tensor.mean()
        reward_std = rewards_tensor.std(unbiased=False)
        normalized = rewards_tensor - reward_mean
        if reward_std.item() > 0:
            normalized = normalized / (reward_std + 1e-8)

        gradient_estimate = torch.zeros_like(theta)
        for eps, normalized_reward in zip(perturbations, normalized):
            gradient_estimate.add_(normalized_reward * eps)
        gradient_estimate /= float(len(perturbations) * sigma)
        theta = theta + learning_rate * gradient_estimate

        _load_flat_parameters(model, theta, spec)
        epoch_best = max(rewards)
        if epoch_best > best_reward:
            best_reward = epoch_best
            best_theta = theta.clone()

        history.append(
            NESEpochRecord(
                epoch=epoch,
                reward_mean=float(reward_mean.item()),
                reward_std=float(reward_std.item()),
                best_reward=float(best_reward),
            )
        )

    _load_flat_parameters(model, best_theta, spec)
    return history
