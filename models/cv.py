"""Purged + Embargo 时序交叉验证，降低标签重叠导致的过拟合虚高。"""

from __future__ import annotations

from typing import Generator, Optional, Tuple

import numpy as np


class PurgedTimeSeriesSplit:
    """
    时序 K 折 + purge（去掉训练尾与验证头重叠样本）+ embargo（验证后禁入训练）。

    对 horizon=1 的二分类，purge/embargo 取 3~10 根通常足够。
    """

    def __init__(
        self,
        n_splits: int = 5,
        purge: int = 5,
        embargo: int = 5,
        min_train: int = 80,
        min_test: int = 30,
    ) -> None:
        self.n_splits = max(2, int(n_splits))
        self.purge = max(0, int(purge))
        self.embargo = max(0, int(embargo))
        self.min_train = int(min_train)
        self.min_test = int(min_test)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(
        self,
        X,
        y=None,
        groups=None,
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        n = len(X)
        if n < self.min_train + self.min_test + self.purge + self.embargo:
            # 退化为普通前后切分一次
            cut = max(self.min_train, int(n * 0.75))
            if cut >= n - 5:
                cut = n - max(5, self.min_test)
            tr = np.arange(0, cut)
            te = np.arange(cut, n)
            if len(tr) >= 20 and len(te) >= 10:
                yield tr, te
            return

        # 验证块从后往前均匀铺开
        test_size = max(self.min_test, n // (self.n_splits + 1))
        indices = np.arange(n)

        for i in range(self.n_splits):
            # 第 i 折：测试段靠后滑动
            test_end = n - i * (test_size // 2)
            test_start = test_end - test_size
            if test_start < self.min_train + self.purge:
                continue
            test_start = max(test_start, self.min_train + self.purge)
            test_end = min(test_end, n)
            if test_end - test_start < self.min_test:
                continue

            train_end = test_start - self.purge
            if train_end < self.min_train:
                continue

            train_idx = indices[:train_end]
            test_idx = indices[test_start:test_end]

            # embargo：测试段之后的样本不进入本折训练（已由 train_end 保证）
            # 额外：若还有更早折，embargo 已体现在 purge
            if len(train_idx) < self.min_train or len(test_idx) < max(10, self.min_test // 2):
                continue
            yield train_idx, test_idx


def make_cv(
    n_samples: int,
    n_splits: Optional[int] = None,
    horizon: int = 1,
) -> PurgedTimeSeriesSplit:
    """按样本量自适应折数与 purge/embargo。"""
    if n_splits is None:
        n_splits = min(5, max(2, n_samples // 100))
    purge = max(3, horizon * 3)
    embargo = max(3, horizon * 2)
    return PurgedTimeSeriesSplit(
        n_splits=n_splits,
        purge=purge,
        embargo=embargo,
        min_train=max(60, n_samples // 8),
        min_test=max(25, n_samples // 20),
    )
