"""Registration losses and regularizers."""

from lopt.losses.similarity import dice_loss, get_loss_fn, local_ncc_loss, mse_loss, soft_dice_score, ssd_loss

__all__ = ["dice_loss", "get_loss_fn", "local_ncc_loss", "mse_loss", "soft_dice_score", "ssd_loss"]
