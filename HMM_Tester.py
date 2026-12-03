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
        expected = np.array([[5.94951141e-06, 3.35654127e-06],
                             [6.36309281e-06, 1.18786828e-05],
                             [2.31923636e-05, 2.12076344e-05],
                             [1.47868501e-04, 1.09930583e-04],
                             [5.53789725e-04, 7.58352092e-04],
                             [1.28388595e-03, 2.65593260e-03],
                             [5.37063901e-03, 3.51683893e-03],
                             [1.38586572e-02, 1.03238345e-02],
                             [5.22231680e-02, 7.10275840e-02],
                             [1.19776000e-01, 2.51888000e-01],
                             [5.12000000e-01, 3.16000000e-01],
                             [1.00000000e+00, 1.00000000e+00]])
        print("Beta")
        print(beta)

        for t in range(12):
            for i in range(2):
                 self.assertLess(abs(beta[t,i]-expected[t,i])/(beta[t,i]+expected[t,i]), 0.001) # each should be within 1%.

    def test_gamma(self):
        alpha, beta, gamma, xi = self.HMM.forward_backward()
        expected = np.array([[0.7096331, 0.2903669 ],
                             [0.05784802, 0.94215198],
                             [0.85939789, 0.14060211],
                             [0.21892802, 0.78107198],
                             [0.32822857, 0.67177143],
                             [0.62593039, 0.37406961],
                             [0.73313826, 0.26686174],
                             [0.12111978, 0.87888022],
                             [0.35864067, 0.64135933],
                             [0.61007837, 0.38992163],
                             [0.74783865, 0.25216135],
                             [0.09250942, 0.90749058]])

        print("Gamma")
        print(gamma)

        for t in range(12):
            for i in range(2):
                 self.assertLess(abs(gamma[t,i]-expected[t,i])/(gamma[t,i]+expected[t,i]), 0.001) # each should be within 1%.

    def test_xi(self):
        alpha, beta, gamma, xi = self.HMM.forward_backward()
        expected =np.array( [[[0.01821512, 0.69141798], [0.0396329,  0.25073399]],
                     [[0.03162689, 0.02622113], [0.827771,   0.11438098]],
                     [[0.14246176, 0.71693613], [0.07646627, 0.06413584]],
                     [[0.02131788, 0.19761015], [0.3069107,  0.47416128]],
                     [[0.11414298, 0.2140856 ], [0.51178741, 0.15998402]],
                     [[0.39275056, 0.23317983], [0.3403877,  0.03368191]],
                     [[0.04540381, 0.68773445], [0.07571597, 0.19114577]],
                     [[0.01186671, 0.10925307], [0.34677396, 0.53210626]],
                     [[0.12338359, 0.23525708], [0.48669479, 0.15466454]],
                     [[0.39118036, 0.21889801], [0.35665829, 0.03326334]],
                     [[0.03505494, 0.71278371], [0.05745448, 0.19470686]]])
        for t in range(11):
            for i in range(2):
                for j in range(2):
                 self.assertLess(abs(xi[t,i,j]-expected[t,i,j])/(xi[t,i,j]+expected[t,i,j]), 0.001) # each should be within 1%.

if __name__ == '__main__':
    unittest.main()
