from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class RegistrationState:
    """Container for the optimization state passed to the learned update rule.

    Convention:
    - images are `[B, C, *spatial]`
    - gradients, updates, and transforms are `[B, *spatial, dims]`
    - transforms are stored as normalized displacement fields
    - learned outputs are direct local update fields in the same representation
    """

    fixed: torch.Tensor
    moved: torch.Tensor
    gradient: torch.Tensor
    previous_update: Optional[torch.Tensor]
    transform: torch.Tensor
    scale: int
    iteration: int
