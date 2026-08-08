"""UI tab re-exports."""
from src.ui.tab_live import _tab_live
from src.ui.tab_train import _tab_train
from src.ui.tab_data import _tab_data
from src.ui.tab_backtest import _tab_backtest
from src.ui.tab_settings import _tab_settings

__all__ = ["_tab_live", "_tab_train", "_tab_data", "_tab_backtest", "_tab_settings"]
