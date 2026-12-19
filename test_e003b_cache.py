import unittest
from types import SimpleNamespace
import numpy as np
from e003b import snapshot


class CacheRegression(unittest.TestCase):
    def test_integer_offset_and_padding(self):
        x = np.zeros((1, 8, 256, 128), dtype=np.float16)
        cache = [SimpleNamespace(offset=128, state=(x, x, 128)) for _ in range(28)]
        result = snapshot(cache, 128)
        self.assertEqual(result["logical_bytes"], 14 * 1024**2)
        self.assertEqual(result["buffer_capacity_bytes"], 28 * 1024**2)
        self.assertEqual(result["key_shape"], [1, 8, 128, 128])

    def test_exact_pair(self):
        x = np.zeros((1, 8, 1, 128), dtype=np.float16)
        cache = [SimpleNamespace(offset=1, state=(x, x)) for _ in range(28)]
        self.assertEqual(snapshot(cache, 1)["logical_bytes"], 114688)
