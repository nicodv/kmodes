"""
General sklearn tests for the estimators in kmodes.
"""
from functools import partial

import pytest
import sklearn
from packaging.version import Version
from sklearn.utils import estimator_checks

from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes


ESTIMATORS = (('kmodes', KModes), ('kprototypes', KPrototypes))

KMODES_INCLUDE_CHECKS = (
    'check_estimators_dtypes',
    'check_fit_score_takes_y',
    'check_sample_weights_pandas_series',
    'check_sample_weights_list',
    'check_sample_weights_invariance',
    'check_estimators_fit_returns_self',
    'check_complex_data',
    'check_estimators_empty_data_messages',
    'check_pipeline_consistency',
    'check_estimators_nan_inf',
    'check_estimators_overwrite_params',
    'check_estimator_sparse_data',
    'check_estimators_pickle',
    'check_fit2d_predict1d',
    'check_methods_subset_invariance',
    'check_fit2d_1sample',
    'check_fit2d_1feature',
    'check_fit1d',
    'check_get_params_invariance',
    'check_set_params',
    'check_dict_unchanged',
    'check_dont_overwrite_parameters',
    'check_fit_idempotent',
    'check_clusterer_compute_labels_predict',
    'check_estimators_partial_fit_n_features',
    'check_non_transformer_estimators_n_iter',
)

KPROTOTYPES_INCLUDE_CHECKS = (
    'check_sample_weights_pandas_series',
    'check_sample_weights_list',
    'check_sample_weights_invariance',
    'check_estimator_sparse_data',
    'check_get_params_invariance',
    'check_set_params',
    'check_clusterer_compute_labels_predict',
    'check_estimators_partial_fit_n_features',
)


def test_all_estimator_no_base_class():
    for name, _ in ESTIMATORS:
        assert not name.lower().startswith('base')


@pytest.mark.parametrize('name, estimator_type', ESTIMATORS)
def test_all_estimators(name, estimator_type):
    # scikit-learn 0.22 expects the class. From 0.23 an instance also works.
    estimator = estimator_type if Version(sklearn.__version__) < Version('0.23') else estimator_type()
    estimator_checks.check_parameters_default_constructible(name, estimator)


def _estimator_check_cases():
    for name, estimator_type in ESTIMATORS:
        enabled = (KMODES_INCLUDE_CHECKS if name == 'kmodes'
                   else KPROTOTYPES_INCLUDE_CHECKS)
        estimator = estimator_type()
        if hasattr(estimator_checks, 'estimator_checks_generator'):
            generated = estimator_checks.estimator_checks_generator(estimator)
        else:
            generated = estimator_checks.check_estimator(estimator, generate_only=True)
        for instance, check in generated:
            function = check.func if isinstance(check, partial) else check
            check_name = function.__name__
            if check_name not in enabled:
                continue

            kwargs = (check.keywords or {}) if isinstance(check, partial) else {}
            kind = kwargs.get('kind')
            marks = []
            if name == 'kprototypes' and check_name.startswith('check_sample_weights_'):
                marks.append(pytest.mark.skip(
                    reason='Generic check cannot supply categorical columns to fit.'))
            elif check_name == 'check_sample_weights_invariance' and kind == 'zeros':
                marks.append(pytest.mark.xfail(
                    raises=AssertionError, strict=True,
                    reason='Zero-weight rows can affect KModes initialization.'))

            case_id = f'{name}-{check_name}'
            if kind is not None:
                case_id += f'-{kind}'
            yield pytest.param(instance, check, marks=marks, id=case_id)


@pytest.mark.parametrize('estimator, check', list(_estimator_check_cases()))
def test_non_meta_estimators(estimator, check):
    check(estimator)
