import numpy as np

import lightgbm as lgb


def test_cv_early_stopping_with_initial_model():
    x = np.random.default_rng(42).normal(size=(120, 4))
    y = x[:, 0] - 2 * x[:, 1]
    params = dict(objective="regression", metric="None", num_threads=1, verbosity=-1, min_data_in_leaf=3)
    initial = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=3)
    for model, offset in [(None, 0), (initial, 3)]:
        for patience in (1, 2):
            result = lgb.cv(
                params,
                lgb.Dataset(x, label=y),
                nfold=2,
                stratified=False,
                init_model=model,
                num_boost_round=5,
                return_cvbooster=True,
                feval=lambda preds, data: ("constant", 1.0, False),
                callbacks=[lgb.early_stopping(patience, verbose=False)],
            )
            cv = result.pop("cvbooster")
            assert result and all(len(v) == 1 for v in result.values())
            assert cv.best_iteration == offset + 1
            for fold in cv.boosters:
                assert fold.best_iteration == offset + 1
                assert fold.current_iteration() == offset + 1 + patience
                np.testing.assert_allclose(fold.predict(x), fold.predict(x, num_iteration=offset + 1))
