import tempfile
import unittest

import numpy as np
import pandas as pd

from src.models.tree_models import LightGBMModel, XGBoostModel, CatBoostModel, RandomForestModel


class TreeTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame(np.random.default_rng(42).normal(size=(400, 4)), columns=list('abcd'))
        self.X.iloc[0, 0] = np.inf
        self.X.iloc[-1, 2] = np.nan

    def test_tasks(self):
        for cls, loss in [(LightGBMModel, {'objective': 'huber'}),
                          (XGBoostModel, {'objective': 'reg:pseudohubererror'}),
                          (CatBoostModel, {'loss_function': 'Huber:delta=1'}),
                          (RandomForestModel, {})]:
            for n in (2, 3, 0):
                with self.subTest(cls=cls, n=n):
                    count = 'iterations' if cls is CatBoostModel else 'n_estimators'
                    y = pd.Series(np.arange(400) % n) if n else self.X.b
                    model = cls('classification' if n else 'regression',
                                {count: 4, **({} if n else loss)})
                    model.fit(self.X[:300], y[:300], self.X[300:], y[300:], np.ones(300))
                    self.assertTrue(model.training_info_['top_features'])
                    if cls is not RandomForestModel:
                        self.assertTrue(np.isfinite(model.training_info_['val_best_score']))
                    if n:
                        self.assertEqual(model.predict_proba(self.X).shape, (400, n))
                    self.assertTrue(np.isfinite(model.predict(self.X)).all())

    def test_rf_save(self):
        model = RandomForestModel('regression', {'n_estimators': 3}).fit(self.X, self.X.b)
        with tempfile.TemporaryDirectory() as folder:
            loaded = model.load(model.save(folder + '/rf.pkl'))
            np.testing.assert_allclose(loaded.predict(self.X), model.predict(self.X))

    def test_offset_holdout(self):
        from src.models.offset_engine import OffsetFactorEngine
        from unittest.mock import Mock
        config = Mock()
        config.get_section.return_value = {'offset': {'forward_bars': 1, 'objective': 'huber',
                                                      'half_life_bars': 100}}
        frame = self.X.assign(close=100 + self.X.b)
        engine = OffsetFactorEngine(config).fit(frame[:260], frame[260:])
        info = engine.model.training_info_
        self.assertEqual((info['n_val'], info['n_calib']), (68, 70))
        engine.fit(frame)
        info = engine.model.training_info_
        self.assertEqual(info['params']['n_estimators'], 300)
        self.assertEqual(info['n_train'] + info['n_calib'], 398)
