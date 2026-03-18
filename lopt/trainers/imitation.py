from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class EpochRecord:
    epoch: int
    loss: float


def train_imitation(
    model: nn.Module,
    dataset: Dataset,
    *,
    epochs: int = 50,
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    device: torch.device | str = "cpu",
) -> List[EpochRecord]:
    """Train the update net to imitate teacher velocity fields."""

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    history: List[EpochRecord] = []

    for epoch in range(epochs):
        total_loss = 0.0
        total_items = 0
        for batch in loader:
            inputs = batch["inputs"].to(device)
            targets = batch["target"].to(device)

            optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()

            batch_size_actual = inputs.shape[0]
            total_loss += float(loss.detach().item()) * batch_size_actual
            total_items += batch_size_actual

        history.append(EpochRecord(epoch=epoch, loss=total_loss / max(total_items, 1)))

    return history
