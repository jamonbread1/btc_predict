"""计划 C：自动因子挖掘与因子库。"""

from .registry import FactorRegistry
from .atoms import ATOM_NAMES, compute_atom_matrix
from .evaluate import calc_ic, calc_rank_ic, calc_oos_rank_ic
from .miner import FactorMiner

__all__ = [
    "FactorRegistry",
    "ATOM_NAMES",
    "compute_atom_matrix",
    "calc_ic",
    "calc_rank_ic",
    "calc_oos_rank_ic",
    "FactorMiner",
]
