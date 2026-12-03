from typing import Optional, Tuple, List

import numpy as np

class HMM:
    def __init__(self, prior:np.ndarray, transitions:np.ndarray, emissions:np.ndarray):
        self.prior = prior  # π
        self.num_hidden = self.prior.shape[0]  # Number of hidden states
        self.transitions=transitions # A
        if self.transitions.shape != (self.num_hidden, self.num_hidden):
            raise Exception("Problem with shape of the transition matrix.")
        self.emissions = emissions # B
        if self.emissions.shape[0] != self.num_hidden:
            raise Exception("Problem with shape of the emission matrix.")
        self.num_visible_states = self.emissions.shape[1]  # Number of observable states
        self.observations:Optional[np.ndarray] = None
        self.num_obs = 0


    def set_observations(self, obs:np.ndarray):
        self.observations = obs
        self.num_obs = obs.shape[0]    # number of observations made (time steps)

    def calculate_viterbi(self) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        :param observations: a list of N observations (0-15 each) of the observable states
        :return: the viterbi matrix, the back matrix, and the most likely path of hidden states, a list of N hidden state indices.
        """
        N = self.num_obs
        # initialize the V matrix and the back matrix
        V = np.zeros((N, self.num_hidden), dtype=float)
        V[0] = self.prior * self.emissions[:,self.observations[0]]
        back = np.zeros((self.num_obs, self.num_hidden), dtype=np.uint8)  # integers

        # TODO 1a: build up the Viterbi matrix and the back matrix.
        for t in range(1, N):
            for j in range(self.num_hidden):
                max_value = 0
                for i in range(self.num_hidden):
                    value = V[t-1,i] * self.transitions[i,j] * self.emissions[j,self.observations[t]]
                    if value > max_value:
                        max_value = value
                        back[t, j] = i
                V[t,j] = max_value

        # TODO 1b: backtrack through the "back" matrix, calculate the path - i.e. the numbers of the most likely
        # hidden states, in order.
        path = []
        loc = int(np.argmax(V[-1]))
        path.append(loc)
        t = self.num_obs-1
        while t>0:
            loc = int(back[t,loc])
            path.insert(0,loc)
            t-=1
        return V, back, path

    def forward(self) -> np.ndarray:
        """
        generates a grid of alpha values (num_obs x num_hidden)
        :return:
        """
        alpha = np.zeros((self.num_obs,self.num_hidden), dtype=float)

        # TODO 2a: set alpha[0] row to product of the prior and the emissions for the 0th observation.
        alpha[0] = self.prior * self.emissions[:,self.observations[0]]

        # TODO 2b: build the rest of the alpha grid.
        for t in range(1, self.num_obs):
            for j in range(self.num_hidden):
                for i in range(self.num_hidden):
                    alpha[t,j] += alpha[t-1,i] * self.transitions[i, j] * self.emissions[j, self.observations[t]]


        return alpha

    def backward(self) -> np.ndarray:
        """
        generates a grid of beta values (num_obs x num_hidden)
        :return:
        """

        beta = np.zeros((self.num_obs, self.num_hidden), dtype=float)

        # set last row of beta to all 1s.
        beta[-1] = [1 for _ in range(self.num_hidden)]

        # TODO 3: build the rest of the beta grid.
        for t in range(self.num_obs-2, -1, -1):
            for j in range(self.num_hidden):
                for i in range(self.num_hidden):
                    beta[t,j] += beta[t+1,i] * self.transitions[j, i] * self.emissions[i, self.observations[t+1]]

        return beta

    def forward_backward(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Uses the forward-backward algorithm to generate alpha, beta, gamma, and xi matrices.
        :return:
        """
        alpha = self.forward()
        beta = self.backward()

        # self.print_matrix(alpha)
        # print(f"{beta=}")
        # generate gamma, the probability matrix - I've done this one for you.
        product = alpha * beta  # cellwise multiply
        # print("-"*30)
        # self.print_matrix(product)
        row_total = np.sum(product, axis=1)
        # print("*"*30)
        # self.print_matrix(row_total[None,:])
        gamma = product/row_total[:, None]

        # print(gamma)
        # I've done this one for you, too.
        xi = np.zeros((self.num_obs-1, self.num_hidden, self.num_hidden), dtype=float)
        for t in range(self.num_obs-1):
            denominator = 0
            for i in range(self.num_hidden):
                for j in range(self.num_hidden):
                    xi[t, i, j] = alpha[t, i] * self.transitions[i, j] * beta[t + 1, j] * self.emissions[j, self.observations[t + 1]]
                    denominator += xi[t, i, j]

            xi[t, :, :] /= denominator

        return alpha, beta, gamma, xi

    def baum_welch(self, num_iterations=-1):
        if num_iterations == -1:
            num_iterations = 9999
        iteration = 0
        while iteration < num_iterations:
            alpha, beta, gamma, xi = self.forward_backward()  # Expectation
            old_prior = self.prior
            old_transitions = self.transitions
            old_emissions = self.emissions
            self.maximization(gamma, xi)
            if ((old_prior == self.prior).all() and (old_transitions == self.transitions).all() and
                    (old_emissions == self.emissions).all()):
                break
            iteration+=1

    def maximization(self, gamma:np.ndarray, xi:np.ndarray):
        """
        recalculates prior, transmission and emission matrices, based on gamma and xi matrices.
        :param gamma:
        :param xi:
        :return:
        """
        # TODO 4: you write this one.


        self.prior = gamma[0]

        # print(f"{np.sum(gamma[:-1], axis=0)=}")
        # print(f"{np.sum(xi, axis=0)=}")

        self.transitions = np.sum(xi, axis=0)/np.sum(gamma[:-1], axis=0)[:,None]

        new_emissions = np.zeros((self.num_hidden, self.num_visible_states), dtype=float)
        for i in range(len(self.observations)):
            j = self.observations[i]
            new_emissions[:,j] += gamma[i]

        self.emissions = new_emissions/np.sum(gamma, axis=0)[:,None]


    def print_matrix(self, M:np.ndarray):
        for row in M:
            for cell in row:
                print(f"{cell:.2e}",end=" ")
            print()