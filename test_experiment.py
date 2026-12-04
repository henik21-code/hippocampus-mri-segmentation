import unittest

import numpy as np

from experiment import dice, hd95, normalize, pad, split_cases


class TestSegmentation(unittest.TestCase):
    def test_group_disjointness(self):
        metadata = {"training": [{"image": f"hippocampus_{n:03}.nii.gz"}
                                 for n in range(1, 21)]}
        folds = split_cases(metadata)
        membership = {}
        for fold, cases in folds.items():
            for case, group in cases:
                self.assertEqual(membership.setdefault(group, fold), fold)
        self.assertEqual(len(membership), 10)

    def test_padding_preserves_native_extent(self):
        image = np.ones((3, 5, 6), dtype=np.float32)
        padded, crop = pad(image, (8, 8, 8))
        np.testing.assert_array_equal(padded[crop], image)
        self.assertEqual(normalize(image).dtype, np.float32)

    def test_metrics_and_spacing(self):
        a = np.zeros((8, 8, 8), dtype=bool)
        a[2, 3, 3] = True
        b = np.roll(a, 1, axis=0)
        self.assertEqual(dice(a, a), 1)
        self.assertEqual(dice(a, b), 0)
        self.assertEqual(hd95(a, b, (2.5, 1, 1)), 2.5)
        self.assertTrue(np.isnan(hd95(a, np.zeros_like(a), (1, 1, 1))))


if __name__ == "__main__":
    unittest.main()
