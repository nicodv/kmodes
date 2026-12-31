"""Tests for cluster initialization."""

import unittest
from unittest.mock import Mock

import numpy as np

from kmodes.util.dissim import matching_dissim
from kmodes.util.init_methods import init_cao


class TestCao(unittest.TestCase):

    def test_distances_to_each_centroid_computed_once(self):
        # All rows have equal density. The last two candidates tie,
        # so the first one in the data must be selected first.
        data = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        dissim = Mock(wraps=matching_dissim)

        centroids = init_cao(data, 4, dissim)

        np.testing.assert_array_equal(centroids, data[[0, 3, 1, 2]])
        self.assertEqual(dissim.call_count, 3)
