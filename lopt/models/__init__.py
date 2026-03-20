"""Learned optimizer network definitions."""

from lopt.models.update_net import ResidualUpdateNet, ScaleOnlyResidualNet, UpdateNet

__all__ = ["UpdateNet", "ResidualUpdateNet", "ScaleOnlyResidualNet"]
