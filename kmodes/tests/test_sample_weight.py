"""Tests for the containers and dtypes accepted as sample_weight"""

import numpy as np
import pandas as pd
import pytest

from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes

RNG = np.random.RandomState(0)
CATEGORICAL = RNG.randint(0, 4, (60, 4))
MIXED = np.column_stack(
    [RNG.normal(size=60).astype(object), CATEGORICAL.astype(str)]
)
WEIGHTS = RNG.randint(50, 200, 60).tolist()

ESTIMATORS = pytest.mark.parametrize('estimator, data, kwargs', [
    (KModes, CATEGORICAL, {}),
    (KPrototypes, MIXED, {'categorical': [1, 2, 3, 4]}),
])


def assert_same_fit(estimator, data, kwargs, sample_weight):
    expected, actual = (
        estimator(n_clusters=3, n_init=1, random_state=0)
        .fit(data, sample_weight=weight, **kwargs)
        for weight in (WEIGHTS, sample_weight)
    )
    np.testing.assert_array_equal(actual.labels_, expected.labels_)
    np.testing.assert_array_equal(
        actual.cluster_centroids_, expected.cluster_centroids_)
    assert actual.cost_ == pytest.approx(expected.cost_)


@ESTIMATORS
@pytest.mark.parametrize('dtype', ['uint8', 'int32', 'int64', 'float32', 'float64'])
def test_sample_weight_numpy_dtypes(estimator, data, kwargs, dtype):
    assert_same_fit(estimator, data, kwargs, np.array(WEIGHTS, dtype=dtype))


@ESTIMATORS
@pytest.mark.parametrize('offset', [0, 1000])
def test_sample_weight_series_uses_position(estimator, data, kwargs, offset):
    index = np.random.RandomState(1).permutation(60) + offset
    assert_same_fit(estimator, data, kwargs, pd.Series(WEIGHTS, index=index))
