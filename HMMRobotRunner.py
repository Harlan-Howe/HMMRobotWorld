import random
from typing import Optional, List, Tuple

import cv2
import numpy as np

from HMM import HMM
from HMMRobotWorldViewer import HMMRobotWorldViewer

OBSERVATION_ACCURACY_RATE = 1.0

class HMMRobotRunner:
    def __init__(self):
        self.world = self.load_file("HMM Robot World - Sheet1.tsv")
        self.num_open_squares = np.count_nonzero(self.world == 0)
        # self.pi_matrix: Optional[np.ndarray] = None
        self.transition_matrix: Optional[np.ndarray] = None
        self.emission_matrix: Optional[np.ndarray] = None
        # self.viewer = None
        self.HMM = self.build_HMM()
        self.viewer = HMMRobotWorldViewer(self.world)
        self.viewer.display_world(wait_for_keystroke=False, dismiss=False)

        path, obs = self.generate_path_and_observations(60)


        ps = [1/self.num_open_squares for _ in range(self.num_open_squares)]
        self.viewer.set_probabilities_list(ps)
        self.viewer.display_observations(observation_list=obs, accuracy=OBSERVATION_ACCURACY_RATE)
        self.viewer.display_world()
        self.HMM.set_observations(np.array(obs))

        self.demo_viterbi(path)

        # self.test_forward_backward(obs)
        pi_matrix, trans, emissions = self.HMM.baum_welch(obs)
        print(f"PI:\n{pi_matrix}")
        print("-"*20+f"\nTrans:\n{trans}")
        print("-"*20+f"\nObservations:\n{emissions}")

    def test_forward_backward(self, obs: list[int]):
        probabilities = self.calculate_probabilities(obs)
        for i in range(len(obs)):
            self.viewer.set_probabilities_list(probabilities[i])
            self.viewer.display_world(False, False)
            self.viewer.display_observations(observation_list=obs, accuracy=OBSERVATION_ACCURACY_RATE,
                                             highlight_obs_num=i)
            cv2.waitKey(500)

    def demo_viterbi(self, actual_path: list[int]):
        """
        Based on the list of observations, predict what the path of the robot was and compare it visually with the path
        the robot actually took.
        :param actual_path: an equally sized list of square numbers that the robot actually took, as our ground truth.
        :return: None
        """
        V, back, predicted_path = self.HMM.calculate_viterbi()

        missed = 0
        for i in range(len(actual_path)):
            print(f"{chr(i + 65)}\t{actual_path[i]}\t{predicted_path[i]}")
            if actual_path[i] != predicted_path[i]:
                missed += 1
        print(f'Num missed = {missed}')
        print(f"Accuracy = {(1 - missed / len(actual_path)) * 100:3.2f}%")
        print(f"Observtion Accuracy = {OBSERVATION_ACCURACY_RATE * 100:3.2f}")
        self.viewer.display_world(wait_for_keystroke=False, dismiss=False)

        self.viewer.draw_path(predicted_path)

    def load_file(self, filename) -> np.ndarray:
        """
        read the data from the file to establish our ground truth map.
        :param filename: the name of the file to open.
        :return: a 2d numpy array of 0 and 1 values representing our map.
        """
        map_list = []
        try:
            with open(file=filename, mode='r') as f:
                for line in f:
                    parts = line.split("\t")
                    row = []
                    for p in parts:
                        row.append(int(p))
                    map_list.append(row)
        except FileNotFoundError:
            print(f"Error: The file '{filename}' was not found.")
        except Exception as e:
            print(f"An error occurred: {e}")
        finally:
            f.close()
        return np.array(map_list)

    def build_HMM(self) -> HMM:
        """
        Constructs the "actual" self.transition_matrix and self.observation_matrix used behind the scenes and creates a
        HMM with them.
        :return: a newly created HMM.
        """
        numbered_map = self.world * -1
        count = 0
        for row in range(self.world.shape[0]):
            for col in range(self.world.shape[1]):
                if self.world[row, col] == 0:
                    numbered_map[row, col] = count
                    count += 1
        pi_matrix = np.ones(self.num_open_squares, dtype=float) / self.num_open_squares
        transition_matrix = np.zeros((self.num_open_squares, self.num_open_squares), dtype=float)
        emission_matrix = np.zeros((self.num_open_squares, 16), dtype=float)

        deltas = ((-1, 0), (0, 1), (1, 0), (0, -1))  # N/1, E/2, S/4, W/8
        for row in range(numbered_map.shape[0]):
            for col in range(numbered_map.shape[1]):
                index = numbered_map[row, col]
                if index > -1:
                    option_count = 0
                    observation_probabilities = [OBSERVATION_ACCURACY_RATE for _ in range(4)]  #  assume we likely see a wall in all directions.
                    dir_num = 0
                    for dr, dc in deltas:
                        val_at_delta = numbered_map[row+dr, col+dc]
                        if val_at_delta > -1:
                            transition_matrix[index, val_at_delta] = 0.25
                            option_count += 1
                            #  in this direction, we see no wall, so invert that probability.
                            observation_probabilities[dir_num] = 1 - observation_probabilities[dir_num]
                        dir_num += 1
                    transition_matrix[index, index] = (4 - option_count) * 0.25
                    # generate the 16 probabilities for observing walls in the four directions.
                    for n in range(2):
                        for e in range(2):
                            for s in range(2):
                                for w in range(2):
                                    value = ((2 * n - 1) * observation_probabilities[0] + 1 - n) * \
                                            ((2 * e - 1) * observation_probabilities[1] + 1 - e) * \
                                            ((2 * s - 1) * observation_probabilities[2] + 1 - s) * \
                                            ((2 * w - 1) * observation_probabilities[3] + 1 - w)
                                    loc = n + 2 * e + 4 * s + 8 * w
                                    emission_matrix[index,loc] = value
        self.transition_matrix = transition_matrix
        self.emission_matrix = emission_matrix
        return HMM(pi_matrix, transition_matrix, emission_matrix)

    def generate_path_and_observations(self, N: int) -> Tuple[List[int],List[int]]:
        """
        generates a "behind the scenes" path of N steps that the robot actually followed, and the corresponding N
        observations that the robot made about its surroundings.
        :param N: the number of steps to generate
        :return: the actual path (a list of N square numbers) and the observations (a list of N observation values 0-15)
        """
        hidden_path: List[int] = []
        observations: List[int] = []

        p = random.randint(0, self.num_open_squares-1)
        for n in range(N):
            sum = 0
            rnd = random.random()
            hidden_path.append(p)
            for i in range(16):
                sum+= self.emission_matrix[p][i]
                if rnd <= sum:
                    observations.append(i)
                    break
            rnd2 = random.random()
            sum = 0
            for i in range(self.num_open_squares):
                sum += self.transition_matrix[p][i]
                if rnd <= sum:
                    p = i
                    break
            if self.viewer is not None:
                self.viewer.display_observations(observations, accuracy=OBSERVATION_ACCURACY_RATE)


        return hidden_path, observations


if __name__ == "__main__":
    hmm_RR = HMMRobotRunner()


