import math
import random
from cmath import nan
from typing import List, Tuple, Optional

import cv2
import numpy as np

OBSERVATION_DELAY = 50
OBSERVATIONS_PER_ROW = 20

CELL_SIZE = 40

class HMMRobotWorldViewer:

    def __init__(self, base_world: np.ndarray):
        self.base = base_world
        self.probabilities_list: Optional[List[float]] = None

    def set_probabilities_list(self, ps: Optional[np.ndarray]):
        self.probabilities_list = ps

    def display_world(self, wait_for_keystroke: bool = True, dismiss: bool = True):
        canvas = self.build_starter()

        cv2.imshow("World", canvas)
        cv2.moveWindow("World", 0, 7 * CELL_SIZE)
        if wait_for_keystroke:
            cv2.waitKey()
        if dismiss:
            cv2.destroyWindow("World")

    def display_observations(self, observation_list: List[int], accuracy: float = 1.0, highlight_obs_num:int = -1):
        canvas = np.ones((int(2*CELL_SIZE*(1+(len(observation_list)-1)//OBSERVATIONS_PER_ROW)),
                          int(1.75*CELL_SIZE*min(OBSERVATIONS_PER_ROW, len(observation_list))),3),
                         dtype=np.uint8) * 127
        canvas[:, :, 0:2] = 0.65

        for i in range(len(observation_list)):
            h_offset = int(0.5*CELL_SIZE+1.75*CELL_SIZE*(i%OBSERVATIONS_PER_ROW))
            v_offset = int(2*CELL_SIZE*(i//OBSERVATIONS_PER_ROW))
            self.draw_observation_box_at(canvas=canvas,
                                         topleft=(h_offset, v_offset+CELL_SIZE//4),
                                         filled = observation_list[i] & 1 == 1,
                                         accuracy = accuracy)
            self.draw_observation_box_at(canvas=canvas,
                                         topleft=(h_offset+CELL_SIZE//2, v_offset+3*CELL_SIZE//4),
                                         filled=observation_list[i] & 2 == 2,
                                         accuracy = accuracy)
            self.draw_observation_box_at(canvas=canvas,
                                         topleft=(h_offset, v_offset + 5*CELL_SIZE//4),
                                         filled = observation_list[i] & 4 == 4,
                                         accuracy = accuracy)
            self.draw_observation_box_at(canvas=canvas,
                                         topleft=(h_offset - CELL_SIZE // 2, v_offset+3*CELL_SIZE // 4),
                                         filled=observation_list[i] & 8 == 8,
                                         accuracy = accuracy)
            cv2.circle(img=canvas,center=(h_offset+CELL_SIZE//4, v_offset+CELL_SIZE),
                       radius = CELL_SIZE//4, color = (127, 127, 192), thickness = -1)
            cv2.putText(img=canvas, text=f"{chr(i+65)}", org=(h_offset+3*CELL_SIZE//16, v_offset+CELL_SIZE+7), fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                        fontScale= 0.375, color = (0,0,0))

        if highlight_obs_num >= 0:
            h_offset = int(0.25 * CELL_SIZE + 1.75 * CELL_SIZE * (highlight_obs_num % OBSERVATIONS_PER_ROW))
            v_offset = int(2 * CELL_SIZE * (highlight_obs_num // OBSERVATIONS_PER_ROW))
            cv2.rectangle(img=canvas, pt1=(h_offset-CELL_SIZE//2, v_offset),
                          pt2 = (h_offset+(3*CELL_SIZE)//2, v_offset+2* CELL_SIZE),
                          color=(255, 0, 0),
                          thickness = 3)
        cv2.imshow("Observations",canvas)
        cv2.waitKey(OBSERVATION_DELAY)

    def draw_observation_box_at(self, canvas: np.ndarray, topleft:Tuple[int,int], filled:bool, accuracy:float = 1.0):
        if filled:
            cv2.rectangle(img=canvas,
                          pt1=topleft,
                          pt2 = (int(topleft[0]+CELL_SIZE/2), int(topleft[1]+CELL_SIZE/2)),
                          color= (0,0,0),
                          thickness= -1)
            if accuracy < 1:
                for x in range(topleft[0], topleft[0]+CELL_SIZE//2+1):
                    for y in range(topleft[1], topleft[1]+CELL_SIZE//2+1):
                        if random.random() > accuracy:
                            canvas[y, x] = (255,255,255)
                            # cv2.rectangle(img=canvas, pt1=(x, y), pt2=(x+1, y+1), color = (255,255,255), thickness= -1)
        else:
            cv2.rectangle(img=canvas,
                          pt1=topleft,
                          pt2=(int(topleft[0] + CELL_SIZE / 2), int(topleft[1] + CELL_SIZE / 2)),
                          color=(255,255,255),
                          thickness=-1)
            if accuracy < 1:
                for x in range(topleft[0], topleft[0]+CELL_SIZE//2+1):
                    for y in range(topleft[1], topleft[1]+CELL_SIZE//2+1):
                        if random.random() > accuracy:
                            canvas[y,x] = (0, 0, 0)
                            # cv2.rectangle(img=canvas, pt1=(x, y), pt2=(x + 1, y + 1), color=(0, 0, 0), thickness=-1)
    def build_starter(self) -> np.ndarray:
        space_num = 0
        self.coordinate_list:List[Tuple[int, int]] = []
        result = np.zeros((self.base.shape[0]*CELL_SIZE, self.base.shape[1]*CELL_SIZE, 3), dtype=np.uint8)
        for row in range(self.base.shape[0]):
            for col in range(self.base.shape[1]):
                if self.base[row, col] == 0:
                    cv2.rectangle(img=result,
                                  pt1=(CELL_SIZE*col+1, CELL_SIZE*row+1),
                                  pt2=(CELL_SIZE*(col+1)-1, CELL_SIZE*(row+1)-1),
                                  color=(255, 255, 255),
                                  thickness=-1)
                    if self.probabilities_list is not None and len(self.probabilities_list)>space_num:
                        prob:float = self.probabilities_list[space_num]
                        if not math.isnan(prob):
                            cv2.circle(img=result,
                                   center=(CELL_SIZE * col + CELL_SIZE // 2, CELL_SIZE * row + CELL_SIZE // 2),
                                   radius= CELL_SIZE // 3,
                                   color=(int(127 - 127 * prob), int(127 - 127 * prob), int(255 - 127 * prob)),
                                   thickness=int(prob * CELL_SIZE//3))
                    cv2.putText(img=result,
                                text=f"{space_num}",
                                org=(int(CELL_SIZE * (col + 0.25))+1, int(CELL_SIZE * (row + 0.75))+1),
                                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                                fontScale=0.5,
                                color=(255, 255, 255),
                                thickness=2)
                    self.coordinate_list.append((row, col))
                    cv2.putText(img=result,
                                text=f"{space_num}",
                                org=(int(CELL_SIZE*(col + 0.25)), int(CELL_SIZE*(row + 0.75))),
                                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                                fontScale=0.5,
                                color=(127, 64, 0),
                                thickness=2)
                    space_num += 1
        return result



    def draw_path(self, stops:List[int]):
        canvas = self.build_starter()
        last_x:Optional[int] = None
        last_y:Optional[int] = None
        theta = 0
        for spot in stops:
            x = int((self.coordinate_list[spot][1]+0.2+0.6*random.random())*CELL_SIZE)
            y = int((self.coordinate_list[spot][0]+0.2+0.6*random.random())*CELL_SIZE)
            if last_x is not None and last_y is not None:
                cv2.line(img=canvas,
                         pt1=(last_x, last_y),
                         pt2= (x, y),
                         color=(int(255*(0.5+0.2*math.sin(theta))),
                                int(255*(0.5+0.2*math.cos(2*theta))),
                                int(255*(0.5+0.2*math.sin(theta/3)))),
                         thickness=2)
            last_x = x
            last_y = y
            theta += math.pi * 2/ len(stops)

        cv2.imshow("World", canvas)
        cv2.waitKey()


