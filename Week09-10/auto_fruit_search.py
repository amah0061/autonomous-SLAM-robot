# M4 - Autonomous fruit searching

# basic python packages
import sys, os
import cv2
import numpy as np
import json
import argparse
import time
from operate import Operate
import pygame   
import util.measure as measure
from obstacle import Circle
from RRTC import RRTC
from pathfinding.core.diagonal_movement import DiagonalMovement
#from pathfinding.finder import BY_END, Finder, MAX_RUNS, TIME_LIMIT
from pathfinding.core.diagonal_movement import DiagonalMovement
from pathfinding.core.heuristic import manhattan, octile
from pathfinding.core.util import backtrace, bi_backtrace
from pathfinding.core.node import GridNode
from vector_helpers import get_angle_between_points, clamp_angle
from customAStarFinder import CustomAStarFinder, create_matrix, create_matrix_small
gt_dict = None
# sys.path.insert(0, "{}/slam".format(os.getcwd()))
# from slam.ekf import EKF
# from slam.robot import Robot
# import slam.aruco_detector as aruco

import itertools

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# import utility functions
sys.path.insert(0, "util")
from util.pibot import PenguinPi
import util.measure as measure
from pathfinding.core.grid import Grid
from pathfinding.finder.a_star import AStarFinder
from reading_inputs import read_true_map, read_search_list, print_target_fruits_pos, read_fruit_dict, read_true_map_fruit
from customAStarFinder import scale_factor, matrix_init

# Waypoint navigation
# the robot automatically drives to a given [x,y] coordinate
# note that this function requires your camera and wheel calibration parameters from M2, and the "util" folder from M1
# fully automatic navigation:
# try developing a path-finding algorithm that produces the waypoints automatically
args = {}
matrix = None
operate = None
aruco_true_pos = None
search_list = None
global robot_pose
matrix_small = None
def drive_to_point(waypoint, operate, robot_pose, move=True,  forward=1):
    fileS = "calibration/param/scale.txt"
    scale = np.loadtxt(fileS, delimiter=',')
    fileB = "calibration/param/baseline.txt"
    baseline = np.loadtxt(fileB, delimiter=',')

    ####################################################
    # TODO: replace with your codes to make the robot drive to the waypoint
    # One simple strategy is to first turn on the spot facing the waypoint,
    # then drive straight to the way point
    try:
        waypoint[1]
    except:
        waypoint = waypoint[0]
    wheel_vel = 20  # tick
    #print("Driving to waypoint [{:.2f}, {:.2f}]".format(waypoint[0], waypoint[1]))
    # 1. Calculate the required angle to turn
    dx = waypoint[0] - robot_pose[0]
    dy = waypoint[1] - robot_pose[1]
    #print(waypoint, "waypoint")
    #print(robot_pose, "robot pose")
    distance = np.sqrt(dx**2 + dy**2)

    # Calculate the angle to the waypoint relative to the positive x-axis
    angle_to_waypoint = np.arctan2(dy, dx)
    #print(angle_to_waypoint, "angle to waypoint")
    # Calculate the angle difference between the robot's current heading and the desired heading
    # robot_pose[2] is the robot's current orientation (theta)
    angle_diff = angle_to_waypoint - robot_pose[2]
    #print(angle_diff, "angle diff")
    # Normalize the angle difference to be within [-pi, pi]
    angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
    #print(angle_diff, "angle diff")
    # 2. Calculate the time needed to turn
    # The angular velocity of the robot turning on the spot
    # A positive wheel_vel means turning right, negative means turning left
    # The baseline is the distance between the wheels
    # The scale is the conversion from ticks/s to mm/s
    angular_velocity = (wheel_vel * scale * 2) / baseline  # rad/s
    if forward == 1:
        turn_time = np.array(abs(angle_diff) / angular_velocity).reshape(1,)
    else:
        turn_time = [0]
    # Determine the direction of turn (left or right)
    turn_direction = 1 if angle_diff > 0 else -1
    
    # turn towards the waypoint
    #print("Turning for {:.2f} seconds".format(turn_time[0]))
    if turn_time != 0:
        if move:
            lv, rv = operate.pibot.set_velocity([0, turn_direction], turning_tick=wheel_vel, time=turn_time[0])
            turn_meas = measure.Drive(lv, -rv, turn_time[0])
            operate.take_pic()
            operate.update_slam(turn_meas)
    else:
        operate.take_pic()
        operate.update_slam(measure.Drive(0,0,0))

    # 3. Calculate the distance to the waypoint
    
    
    # 4. Calculate the time needed to drive straight
    # The linear velocity of the robot driving straight
    linear_velocity = wheel_vel * scale  # mm/s
    drive_time = np.array(distance / linear_velocity).reshape(1,)

    # after turning, drive straight to the waypoint
    #print("Driving for {:.2f} seconds".format(drive_time[0]))
    #print("Drive velocity: {:2f} mm/s".format(linear_velocity))
    operate.take_pic()
    if drive_time != 0:
        if move:
            ##print("drivign")
            lv, rv = operate.pibot.set_velocity([forward, 0], tick=wheel_vel, time=drive_time[0])
            drive_meas = measure.Drive(lv, -rv, drive_time[0])
            operate.take_pic()
            operate.update_slam(drive_meas)
    else:
        operate.take_pic()
        operate.update_slam(measure.Drive(0,0,0))
    print(operate.ekf.robot.state, "operate.ekf.robot.state")
    #print("Arrived at [{}, {}]".format(waypoint[0], waypoint[1]))
    return drive_time[0] + turn_time[0]



    
"""


def start_display():
    pygame.font.init()
    TITLE_FONT = pygame.font.Font('pics/8-BitMadness.ttf', 35)
    TEXT_FONT = pygame.font.Font('pics/8-BitMadness.ttf', 40)
    
    width, height = 700, 660
    canvas = pygame.display.set_mode((width, height))
    pygame.display.set_caption('ECE4078 2023 Lab')
    pygame.display.set_icon(pygame.image.load('pics/8bit/pibot5.png'))
    canvas.fill((0, 0, 0))
    splash = pygame.image.load('pics/loading.png')
    pibot_animate = [pygame.image.load('pics/8bit/pibot1.png'),
                     pygame.image.load('pics/8bit/pibot2.png'),
                     pygame.image.load('pics/8bit/pibot3.png'),
                     pygame.image.load('pics/8bit/pibot4.png'),
                     pygame.image.load('pics/8bit/pibot5.png')]
    pygame.display.update()
    start = False
    counter = 40
    while not start:
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                start = True
        canvas.blit(splash, (0, 0))
        x_ = min(counter, 600)
        if x_ < 600:
            canvas.blit(pibot_animate[counter % 10 // 2], (x_, 565))
            pygame.display.update()
            counter += 2
    return canvas, start

def visit_aruco_markers(aruco_true_pos):
    # #print(aruco_true_pos, "aruco_true_po1s")
    path = []
    aruco_true_pos = np.insert(aruco_true_pos, 0, [0, 0], axis=0)
    # #print(aruco_true_pos, "aruco_true_pos3")
    start = [0, 0]
    for i in range(1, len(aruco_true_pos)):
        # #print(aruco_true_pos[i-1], aruco_true_pos[i], "aruco_true_pos")
        s_path = generate_path(start, aruco_true_pos[i], matrix)
        start = s_path[-1]
        path.extend(s_path)
        # #print("extended path", path)
    return path

def path_generator(path):
    for i in path:
        yield i


def operate_main_loop(fruits_list, fruits_true_pos, aruco_pos):
    global aruco_true_pos
    aruco_true_pos = aruco_pos
    from numpy import array
    canvas, start = start_display()
    global operate
    operate = Operate(args)
    operate.ekf_on = True
    operate.initialize_landmarks(aruco_true_pos)
    #print(aruco_true_pos, "aruco_true_pos")
    waypoint = None
    global robot_pose
    robot_pose = operate.ekf.robot.state
    path_waypoint_counter = 0
    global matrix, matrix_small
    matrix_init(aruco_true_pos)
    matrix = create_matrix(fruits_true_pos)
    matrix_small = create_matrix_small(fruits_true_pos)
    ##print(min_time, best_path_coords, best_path_names, "min_time, best_path_coords, best_path_names")
    #start = False
    operate.target_est = gt_dict
    level1_generatorX =level1_generator()
    #level2_generatorX = level2_generator()
    ##print("level2_generatorX")
    path = []
    entry_boundary = None
    search_list = read_search_list()
    marker_counter = 0
    operate.draw(canvas, fruits_list, fruits_true_pos, [])
    if args.level >= 3 and args.level <= 4:
        operate.waypoints = list(aruco_pos)
        #print(operate.waypoints)
        search_list = []
    
    for fruit in search_list:
        #print(fruit)
        index = fruits_list.index(fruit)
        operate.waypoints.append(list(fruits_true_pos[index])+[fruit])
    drive_to_point([0,0], operate, robot_pose, move=True)
    print("ran drive to point")
    added = False
    while start:

        robot_pose = operate.ekf.robot.state
        #print(operate.waypoints, "waypoints")
    
        if len(operate.waypoints) > 0:
            if marker_counter >= 10 and added == False:
                added = True
                
            if args.level >= 3 and args.level <= 4:
                marker_counter += 1
                for fruit in search_list:
                    #print(fruit)
                    index = fruits_list.index(fruit)
                    operate.waypoints.append(list(fruits_true_pos[index])+[fruit])
            
            if robot_pose[1] > 1.2:
                input("break")
            try:
                print("going to", operate.waypoints[0][2])
            except:
                pass
            path = generate_path(robot_pose, operate.waypoints[0], matrix)
            if len(path) >= 2:
                entry_boundary = path[-2]
            
            #print("path", path)
            if path == []:
                time.sleep(2.5)
                dist =  np.sqrt((robot_pose[0]-operate.waypoints[0][0])**2 + (robot_pose[1]-operate.waypoints[0][1])**2)
                #print(dist, "dist")
                waypoint = None
                if dist < 0.3:
                    try:
                        print("collected", operate.waypoints[0][2])
                        drive_to_point(entry_boundary, operate, robot_pose, move=True, forward=-1)
                        pass
                    except TypeError:
                        drive_to_point(robot_pose+[0, 0.05, 0], operate, robot_pose, move=True, forward=-1)

                    operate.waypoints.pop(0)
                    #print("deleting", "w_distance")
                else:

                     drive_to_point(robot_pose+np.array([0,0.05,0]).reshape(3,1), operate, robot_pose, move=True, forward=-1)

            else:
                if len(path) > 0:
                    waypoint = path.pop(0)
      
        if (waypoint is not None):
            #print("going to new point")
            #rint(waypoint)
            #input("just enter")
            drive_to_point(waypoint, operate, robot_pose, move=True)
            #drive_to_point((0.1, 0), operate, robot_pose, move=True)
        else:
            pass
        operate.take_pic()
        operate.poseEst()
        ##print(robot_pose, "robot_pose")
        operate.update_keyboard()
        operate.record_data()
        operate.save_image()
        operate.detect_target()
        # visualise\
        #print(operate.target_est, "operate.target_est")
        if args.level >= 4:
            fruits_list, fruits_true_pos = read_fruit_dict(operate.target_est)
        matrix = create_matrix(fruits_true_pos)
        matrix_small = create_matrix_small(fruits_true_pos)
        operate.draw(canvas, fruits_list, fruits_true_pos, path)
        pygame.display.update()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=str, default='M3_prac_map_full.txt') # change to 'M4_true_map_part.txt' for lv2&3
    parser.add_argument("--ip", metavar='', type=str, default='192.168.50.1')
    parser.add_argument("--port", metavar='', type=int, default=8080)
    parser.add_argument("--calib_dir", type=str, default="calibration/param/")
    parser.add_argument("--save_data", action='store_true')
    parser.add_argument("--play_data", action='store_true')
    parser.add_argument("--yolo_model", default='YOLO/model/yolov8_model.pt')
    parser.add_argument("--level", type=int, default=1)
    args, _ = parser.parse_known_args()
    fruits_list, fruits_true_pos, aruco_true_pos, _ = read_true_map(args.map)
    gt_dict = read_true_map_fruit(args.map)
    search_list = read_search_list()
    # #print_target_fruits_pos(search_list, fruits_list, fruits_true_pos)
    operate_main_loop(fruits_list, fruits_true_pos, aruco_true_pos)