"""Runs the rules of a model on the graphics card, through WebGPU (package ``wgpu``).

The rules are recorded as for the compiled core (:mod:`lgca.fast`). :mod:`~lgca.gpu.translate` writes the recorded programs
as shaders, which :class:`~lgca.gpu.core.GpuCore` runs. The card calculates in single precision.
"""

from .card import reason_against
from .engine import GpuBackend

__all__ = ["GpuBackend", "reason_against"]
