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

    def test_alpha(self):
        alpha = self.HMM.forward()
        expected = np.array([[9.10000000e-02, 6.60000000e-02],
                             [6.93600000e-03, 6.05120000e-02],
                             [2.82708000e-02, 5.05811200e-03],
                             [1.12957354e-03, 5.42077466e-03],
                             [4.52189335e-04, 6.75833112e-04],
                             [3.71953301e-04, 1.07454401e-04],
                             [1.04147476e-04, 5.78925482e-05],
                             [6.66780288e-06, 6.49497499e-05],
                             [5.23944336e-06, 6.88911130e-06],
                             [3.88601659e-06, 1.18102387e-06],
                             [1.11436323e-06, 6.08807879e-07],
                             [7.05788847e-08, 6.92358378e-07]])
        for t in range(12):
            for i in range(2):
                 self.assertLess(abs(alpha[t,i]-expected[t,i])/(alpha[t,i]+expected[t,i]), 0.001) # each should be within 1%.

    def test_beta(self):
        beta = self.HMM.backward()
        expected = np.array([[2.11686985e-06, 5.38312309e-06],
                             [4.13451142e-06, 1.70351997e-05],
                             [1.44563336e-05, 3.28864858e-05],
                             [7.15660081e-05, 1.98111360e-04],
                             [3.54287169e-04, 1.19344193e-03],
                             [1.23876632e-03, 2.30394195e-03],
                             [4.33135079e-03, 4.44776438e-03],
                             [8.45966950e-03, 1.40752037e-02],
                             [4.18795520e-02, 8.47903840e-02],
                             [1.46432000e-01, 1.63688000e-01],
                             [5.12000000e-01, 3.16000000e-01],
                             [1.00000000e+00, 1.00000000e+00]])
        for t in range(12):
            for i in range(2):
                 self.assertLess(abs(beta[t,i]-expected[t,i])/(beta[t,i]+expected[t,i]), 0.001) # each should be within 1%.

    def test_gamma(self):
        alpha, beta, gamma, xi = self.HMM.forward_backward()
        expected = np.array([[0.35157451, 0.64842549],
                             [0.02706623, 0.97293377],
                             [0.71072484, 0.28927516],
                             [0.07000532, 0.92999468],
                             [0.16571105, 0.83428895],
                             [0.65049055, 0.34950945],
                             [0.63661383, 0.36338617],
                             [0.05811672, 0.94188328],
                             [0.27306816, 0.72693184],
                             [0.74641863, 0.25358137],
                             [0.74783865, 0.25216135],
                             [0.09250942, 0.90749058]])
        for t in range(12):
            for i in range(2):
                 self.assertLess(abs(gamma[t,i]-expected[t,i])/(gamma[t,i]+expected[t,i]), 0.001) # each should be within 1%.
if __name__ == '__main__':
    unittest.main()
