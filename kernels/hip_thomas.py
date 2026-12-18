"""Select the HIP Thomas kernel behind the AMD baselines (env THOMAS_KERNEL).

cyclic          periodic, one thread per line on the (lines, N) layout (the committed default)
cyclic_T        periodic, coalesced; transposes to (N, lines) and back inside the call (MI350X tab:amd, April 2026)
nonperiodic     non-periodic, (lines, N) layout
nonperiodic_T   non-periodic, coalesced; transposes inside the call
All take rhs of shape (lines, N) and return (lines, N).
"""
from __future__ import annotations
import os

from kernels.thomas_batch_hip import (thomas_cyclic, thomas_cyclic_T,  # noqa: E402
                                            thomas_nonperiodic, thomas_nonperiodic_T)

KERNELS = {'cyclic': thomas_cyclic, 'cyclic_T': thomas_cyclic_T,
           'nonperiodic': thomas_nonperiodic, 'nonperiodic_T': thomas_nonperiodic_T}


def select_thomas(name: str | None = None):
    return KERNELS[name or os.environ.get('THOMAS_KERNEL', 'cyclic')]
