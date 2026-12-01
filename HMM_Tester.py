import unittest

import numpy as np

from HMM import HMM


class MyTestCase(unittest.TestCase):

    def setUp(self):
        pi = np.array([0.70, 0.30])
        A = np.array([[0.2, 0.8],[0.6, 0.4]])
        B = np.array([[0.13, 0.75, 0.12],[0.22, 0.17, 0.61]])
        self.HMM = HMM(pi, A, B)
        self.HMM.set_observations(np.array([0,2,1,0,0,1,1,2,0,1,1,2]))

    def test_something(self):
        self.assertEqual(True, False)  # add assertion here

    def test_viterbi(self):

if __name__ == '__main__':
    unittest.main()
