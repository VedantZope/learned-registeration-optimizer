"""Training loops for imitation and fine-tuning."""

from lopt.trainers.imitation import EpochRecord, train_imitation
from lopt.trainers.nes import NESEpochRecord, train_nes, train_nes_with_eval, train_nes_with_vector_eval
from lopt.trainers.unrolled import UnrolledEpochRecord, finetune_with_unrolling

__all__ = [
    "EpochRecord",
    "NESEpochRecord",
    "UnrolledEpochRecord",
    "finetune_with_unrolling",
    "train_imitation",
    "train_nes",
    "train_nes_with_eval",
    "train_nes_with_vector_eval",
]
