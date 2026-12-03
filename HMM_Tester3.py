import unittest

import numpy as np
from HMM import HMM

class MyTestCase(unittest.TestCase):

    def setUp(self):
        pi = np.array([0.6, 0.4])
        A = np.array([[0.7, 0.3],[0.4, 0.6]])
        # B = np.array([[0.1, 0.9],[0.8, 0.2]])
        # self.HMM = HMM(pi, A, B)
        # self.HMM.set_observations(np.array([0,1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0]))
        # pi = np.array([0.5, 0.5])
        # A = np.array([[0.5, 0.5], [0.5, 0.5]])
        B = np.array([[0.43, 0.33, 0.23], [0.13, 0.48, 0.39]])
        self.HMM = HMM(pi, A, B)
        # self.HMM.set_observations(np.array([0, 1, 2]))
        self.HMM.set_observations(np.array([0, 1, 1, 0, 2, 1, 2, 1, 1, 1, 2, 0]))

    def test_BM_prior_after_1(self):
        self.HMM.baum_welch(1)
        expected = np.array([0.81431344, 0.18568656])
        self.assertLess(np.sum(np.abs(self.HMM.prior-expected)),0.001)

    def test_BM_transitions_after_1(self):
        self.HMM.baum_welch(1)
        expected = np.array([[0.64370699, 0.35629301],
                             [0.36421252, 0.63578748]])
        self.assertLess(np.sum(np.abs(self.HMM.transitions - expected)), 0.001)

    def test_BM_emissions_after_1(self):
        self.HMM.baum_welch(1)
        expected = np.array([[0.36899151, 0.42551727, 0.20549121],
                             [0.11458539, 0.58476276, 0.30065185]])
        self.assertLess(np.sum(np.abs(self.HMM.emissions - expected)), 0.001)

    def test_BM_prior_after_20(self):
        self.HMM.baum_welch(20)
        expected = np.array([1, 0])
        self.assertLess(np.sum(np.abs(self.HMM.prior-expected)),0.001)

    def test_BM_transitions_after_20(self):
        self.HMM.baum_welch(20)
        expected = np.array([[8.30380289e-09, 9.99999992e-01],
                             [2.32086177e-01, 7.67913823e-01]])
        self.assertLess(np.sum(np.abs(self.HMM.transitions - expected)), 0.001)

    def test_BM_emissions_after_20(self):
        self.HMM.baum_welch(20)
        expected = np.array([[9.75910668e-01, 2.40716594e-02, 1.76727850e-05],
                             [2.43647388e-04, 6.63747596e-01, 3.36008757e-01]])
        self.assertLess(np.sum(np.abs(self.HMM.emissions - expected)), 0.001)

if __name__ == '__main__':
    unittest.main()
