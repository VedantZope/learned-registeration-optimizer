"""Training loops for imitation and fine-tuning."""

from lopt.trainers.imitation import EpochRecord, train_imitation
from lopt.trainers.unrolled import UnrolledEpochRecord, finetune_with_unrolling

__all__ = ["EpochRecord", "UnrolledEpochRecord", "finetune_with_unrolling", "train_imitation"]
