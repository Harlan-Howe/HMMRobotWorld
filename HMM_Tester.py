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

    def test_viterbi(self):
        v, back, path = self.HMM.calculate_viterbi()
        expected = np.array(((9.1e-2, 6.6e-2),
                             (4.8e-3, 4.4e-2),
                             (2.0e-2, 3.0e-3),
                             (5.2e-4, 3.5e-3),
                             (2.7e-4, 3.1e-4),
                             (1.4e-4, 3.7e-5),
                             (2.1e-5, 1.9e-5),
                             (1.4e-6, 1.0e-5),
                             (8.0e-7, 9.0e-7),
                             (4.0e-7, 1.1e-7),
                             (6.1e-8, 5.5e-8),
                             (4.0e-9, 3.0e-8)))

        for t in range(12):
            for i in range(2):
                 self.assertLess(abs(v[t,i]-expected[t,i])/(v[t,i]+expected[t,i]), 0.015) # each should be within 15%.

    def test_back(self):
        v, back, path = self.HMM.calculate_viterbi()
        expected = np.array(((0,0),
                             (1,0),
                             (1,1),
                             (0,0),
                             (1,1),
                             (1,0),
                             (0,0),
                             (1,0),
                             (1,1),
                             (1,0),
                             (0,0),
                             (1,0)))
        np.testing.assert_array_equal(back,expected)

    def test_path(self):
        v, back, path = self.HMM.calculate_viterbi()
        print(path)
        print(back)
        expected = [0,1,0,1,1,0,0,1,1,0,0,1]
        self.assertListEqual(path,expected)
if __name__ == '__main__':
    unittest.main()
