"""Breathing-to-EEG generation with an x-prediction diffusion transformer."""

from .config import TrainConfig
from .model import Breath2EEGDenoiser

__all__ = ["Breath2EEGDenoiser", "TrainConfig"]
