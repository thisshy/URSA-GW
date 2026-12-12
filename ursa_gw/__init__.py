"""URSA-GW frequency-domain waveforms for compact binary coalescences."""

from .generator import WaveformGenerator
from .mass_scaling import scale_bbh_modes
from .parameters import PARAMETER_COLUMNS, validate

__version__ = "2.3.1"
__all__ = ["PARAMETER_COLUMNS", "WaveformGenerator", "scale_bbh_modes", "validate"]
