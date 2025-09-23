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
from vector_helpers import get_angle_robot_to_goal, clamp_angle
from customAStarFinder import CustomAStarFinder, create_matrix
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
from reading_inputs import read_true_map, read_search_list, print_target_fruits_pos
from customAStarFinder import scale_factor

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
def drive_to_point(waypoint, operate, robot_pose, move=True,  forward=1):
    fileS = "calibration/param/scale.txt"
    scale = np.loadtxt(fileS, delimiter=',')
    fileB = "calibration/param/baseline.txt"
    baseline = np.loadtxt(fileB, delimiter=',')

    ####################################################
    # TODO: replace with your codes to make the robot drive to the waypoint
    # One simple strategy is to first turn on the spot facing the waypoint,
    # then drive straight to the way point

    wheel_vel = 20  # tick

    # 1. Calculate the required angle to turn
    dx = waypoint[0] - robot_pose[0]
    dy = waypoint[1] - robot_pose[1]
    print(waypoint, "waypoint")
    print(robot_pose, "robot pose")
    distance = np.sqrt(dx**2 + dy**2)

    # Calculate the angle to the waypoint relative to the positive x-axis
    angle_to_waypoint = np.arctan2(dy, dx)
    print(angle_to_waypoint, "angle to waypoint")
    # Calculate the angle difference between the robot's current heading and the desired heading
    # robot_pose[2] is the robot's current orientation (theta)
    angle_diff = angle_to_waypoint - robot_pose[2]
    print(angle_diff, "angle diff")
    # Normalize the angle difference to be within [-pi, pi]
    angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
    print(angle_diff, "angle diff")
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
    print("Turning for {:.2f} seconds".format(turn_time[0]))
    print("Turn velocity: {:2f} rad/s".format(turn_direction * angular_velocity))
    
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
    print("Driving for {:.2f} seconds".format(drive_time[0]))
    print("Drive velocity: {:2f} mm/s".format(linear_velocity))
    operate.take_pic()
    if drive_time != 0:
        if move:
            #print("drivign")
            lv, rv = operate.pibot.set_velocity([forward, 0], tick=wheel_vel, time=drive_time[0])
            drive_meas = measure.Drive(lv, -rv, drive_time[0])
            operate.take_pic()
            operate.update_slam(drive_meas)
    else:
        operate.take_pic()
        operate.update_slam(measure.Drive(0,0,0))
    print(operate.ekf.robot.state, "operate.ekf.robot.state")
    print("Arrived at [{}, {}]".format(waypoint[0], waypoint[1]))
    return drive_time[0] + turn_time[0]



    
"""
def find_shortest_path(fruits_list, fruits_true_pos,aruco_true_pos, matrix):

    Finds the shortest path to visit all fruits using a brute-force approach.

    This function generates all possible permutations of the fruit locations
    and calculates the total time for each path. It returns the path with
    the minimum total time and the corresponding fruit names.

    Args:
        fruits_list (list of str): A list of fruit names.
        fruits_true_pos (list of tuples): A list of (x, y) coordinates for each fruit.
        start (tuple): The (x, y) starting position.
        goal (tuple): The (x, y) final destination.

    Returns:
        tuple: A tuple containing the minimum time, the best path as a list of points,
               and the best path as a list of fruit names.

    # Create a mapping from fruit position to fruit name for easy lookup (only for fruits present in fruits_list)
    search_list = read_search_list()
    fruit_to_pos = {}
    for fruit, pos in zip(fruits_list, fruits_true_pos):
        if fruit not in fruit_to_pos:
            fruit_to_pos[fruit] = []
        fruit_to_pos[fruit].append(pos)

    unique_fruit_permutations = set(itertools.permutations(search_list))
    final_permutations = []
    for fruit_perm in unique_fruit_permutations:
        # For each fruit permutation, get the list of possible coordinates.
        perm_positions = [fruit_to_pos[fruit] for fruit in fruit_perm]
        # Get all combinations of coordinates for this specific fruit order.
        coord_combinations = list(itertools.product(*perm_positions))
        if fruit_perm == ('lemon', 'orange', 'garlic', 'tomato', 'pear'):
            for i in range(len(coord_combinations)):
                print(f"comb {i}",coord_combinations[i])
        for i in range(len(coord_combinations)):
            final_permutations.append({
                'fruit_order': fruit_perm,
                'coordinate_combinations': coord_combinations[i]
            })
    fruit_permutations = final_permutations
    #print(fruit_permutations, "fruit_permutations")
    min_time = float('inf')
    best_path_coords = None
    best_path_names = None
    start = [0,0,0]
    #print(fruit_permutations[0], "fruit_permutations")
    print(f"Generated {len(fruit_permutations)} possible paths to check.")
    # Iterate through each possible ordering of the fruits.
    x  = 0
    for i, path_order in enumerate(fruit_permutations):
        current_time = 0.0
        current_path_coords = [start] + list(path_order['coordinate_combinations'])

        # Calculate time for the first leg: start to the first fruit
        waypoints = generate_path(np.array(start), current_path_coords[1], matrix)
        for i in range(len(waypoints)-1):
            # the 3rd arguement needs to be the previous waypoint
            # use the last 2 waypoints to calculate the orientation
            if len(waypoints) > 1:
                last_angle = np.arctan2(waypoints[i][1] - waypoints[i-1][1], waypoints[i][0] - waypoints[i-1][0])
            else:
                last_angle = 0
            current_time += drive_to_point(waypoints[i+1], None, np.array([waypoints[i][0], waypoints[i][1], last_angle]), move=False)
        # Calculate time for the intermediate legs: from fruit to fruit
        for j in range(1, len(current_path_coords)-1):
            point_a = current_path_coords[j]
            point_b = current_path_coords[j+1]
            if len(waypoints) > 1:
                last_angle = np.arctan2(waypoints[-1][1] - waypoints[-2][1], waypoints[1][0] - waypoints[-2][0])
            else:
                last_angle = 0
            waypoints = generate_path(point_a, point_b, matrix)
            for i in range(len(waypoints)-1):
                # the 3rd arguement needs to be the previous waypoint
                            # use the last 2 waypoints to calculate the orientation
                if i > 0:
                    last_angle = np.arctan2(waypoints[i][1] - waypoints[i-1][1], waypoints[i-1][0] - waypoints[i-1][0])
                current_time += drive_to_point(waypoints[i+1], None, np.array([waypoints[i][0], waypoints[i][1], last_angle]), move=False)

        # Check if this path is the new best path.
        if current_time < min_time:
            min_time = current_time
            best_path_coords = current_path_coords
            best_path_names = path_order['fruit_order']

    return min_time, best_path_coords, best_path_names"""
import multiprocessing
import itertools
import numpy as np

# Assume these functions are defined elsewhere in your code
# from other_module import read_search_list, generate_path, drive_to_point, find_path

def calculate_single_path_time(path_data):
    """
    Calculates the total time for a single path permutation.
    This function will be run in a separate process.
    """
    path_order, start, matrix = path_data['coordinate_combinations'], path_data['start'], path_data['matrix']

    current_time = 0.0
    current_path_coords = [start] + list(path_order)

    # Calculate time for the first leg: start to the first fruit
    waypoints = generate_path(np.array(start), current_path_coords[1], matrix)
    for i in range(len(waypoints) - 1):
        if len(waypoints) > 1:
            last_angle = np.arctan2(waypoints[i][1] - waypoints[i-1][1], waypoints[i][0] - waypoints[i-1][0])
        else:
            last_angle = 0
        current_time += drive_to_point(waypoints[i+1], None, np.array([waypoints[i][0], waypoints[i][1], last_angle]), move=False)
        
    # Calculate time for the intermediate legs: from fruit to fruit
    for j in range(1, len(current_path_coords) - 1):
        point_a = current_path_coords[j]
        point_b = current_path_coords[j+1]
        
        if len(waypoints) > 1:
            last_angle = np.arctan2(waypoints[-1][1] - waypoints[-2][1], waypoints[1][0] - waypoints[-2][0])
        else:
            last_angle = 0
            
        waypoints = generate_path(point_a, point_b, matrix)
        for i in range(len(waypoints) - 1):
            if i > 0:
                last_angle = np.arctan2(waypoints[i][1] - waypoints[i-1][1], waypoints[i-1][0] - waypoints[i-1][0])
            current_time += drive_to_point(waypoints[i+1], None, np.array([waypoints[i][0], waypoints[i][1], last_angle]), move=False)
    
    # Return a tuple of the result and the path_data so you can find the best one later
    return (current_time, path_data['coordinate_combinations'], path_data['fruit_order'])


def find_shortest_path(fruits_list, fruits_true_pos, aruco_true_pos, matrix):
    """
    Finds the shortest path to visit all fruits using a parallelized brute-force approach.
    """
    search_list = read_search_list()
    fruit_to_pos = {}
    for fruit, pos in zip(fruits_list, fruits_true_pos):
        if fruit not in fruit_to_pos:
            fruit_to_pos[fruit] = []
        fruit_to_pos[fruit].append(pos)
        
    unique_fruit_permutations = set(itertools.permutations(search_list))
    
    # This list will hold all the individual tasks to be processed
    tasks_to_process = []
    
    for fruit_perm in unique_fruit_permutations:
        perm_positions = [fruit_to_pos[fruit] for fruit in fruit_perm]
        coord_combinations = list(itertools.product(*perm_positions))
        
        for i in range(len(coord_combinations)):
            tasks_to_process.append({
                'fruit_order': fruit_perm,
                'coordinate_combinations': coord_combinations[i],
                'start': [0,0,0],  # Pass static arguments with each task
                'matrix': matrix,  # Pass static arguments with each task
            })

    # print(f"Generated {len(tasks_to_process)} possible paths to check.")
    
    min_time = float('inf')
    best_path_coords = None
    best_path_names = None
    
    # Use a Pool to manage worker processes
    num_cores = multiprocessing.cpu_count()
    # print(f"Using {num_cores} CPU cores for parallel processing.")
    
    # Use a context manager to ensure the pool is closed properly
    with multiprocessing.Pool(processes=num_cores) as pool:
        # The pool.map() function distributes the tasks and returns results
        # 'calculate_single_path_time' must be a top-level function for pickling
        results = pool.map(calculate_single_path_time, tasks_to_process)

    # Process the results to find the best path
    for current_time, coords, names in results:
        if current_time < min_time:
            min_time = current_time
            best_path_coords = coords
            best_path_names = names

    return min_time, best_path_coords, best_path_names


def generate_path(start, goal, matrix):
    # Convert positions from meters to centimeters
    # Define the offset to handle negative coordinates
    offset = 1.2 * scale_factor  # Convert -1.2 to 0
    start_cm = (int(np.round(start[0] * scale_factor + offset)), int(np.round(start[1] * scale_factor + offset)))
    goal_cm = (int(np.round(goal[0] * scale_factor + offset)), int(np.round(goal[1] * scale_factor + offset)))
    # Scale and offset the start and goal positions
    # Create a grid with all cells walkable


    #print(matrix)
    # Create a Grid instance
    grid = Grid(matrix=matrix)
    # Set start and goal nodes
    # print(start_cm, "start_cm")
    start_node = grid.node(*start_cm)
    goal_node = grid.node(*goal_cm)

    # Create an A* finder instance
    finder = CustomAStarFinder(diagonal_movement=DiagonalMovement.never)

    # Find the path
    path, _ = finder.find_path(start_node, goal_node, grid)
    path = [((x - offset) / scale_factor, (y - offset) / scale_factor) for x, y in path]  # Convert back to meters
    if len(path) >= 1:
        second_to_last_point_grid = np.array(path[-1])
        print(goal)
        last_point_grid = goal[0:2]
        
        # Calculate the vector from the second-to-last point to the last point
        vector = last_point_grid - second_to_last_point_grid
        distance = np.linalg.norm(vector)
        print(path)
        # If the segment is long enough, add the new waypoint
        if distance > (0.13):
            # Normalize the vector to get the direction
            unit_vector = vector / distance
            # Calculate the new waypoint's position 5cm from the goal in grid units
            new_waypoint_grid = last_point_grid - unit_vector * (0.1)
            # Insert the new waypoint into the grid path just before the last point
            path.append(tuple(new_waypoint_grid))
    # Convert path to the required format
    
    # calcualte last_angle using the vectoor between the last 2 waypints
    return path[1:]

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
    # print(aruco_true_pos, "aruco_true_po1s")
    path = []
    aruco_true_pos = np.insert(aruco_true_pos, 0, [0, 0], axis=0)
    # print(aruco_true_pos, "aruco_true_pos3")
    start = [0, 0]
    for i in range(1, len(aruco_true_pos)):
        # print(aruco_true_pos[i-1], aruco_true_pos[i], "aruco_true_pos")
        s_path = generate_path(start, aruco_true_pos[i], matrix)
        start = s_path[-1]
        path.extend(s_path)
        # print("extended path", path)
    return path

def level1_generator():
    global operate
    while True:
        if len(operate.waypoints) == 0:
            yield []
        else:
            lastWaypoint = operate.waypoints.pop(0)
            path = generate_path(robot_pose, lastWaypoint, matrix)
            yield path
            

def level2_generator():
    global operate
    fruits_counter = 0
    step_counter = 0
    # print("level2_generator")
    #path = list(visit_aruco_markers(aruco_true_pos))
    #min_time, best_path_coords, best_path_names = (189.6576248630966, [array([     -0.144,      0.6624]), array([    -1.0272,     -1.0272]), array([     0.5088,       0.864]), array([    -0.8928,     -0.4608]), array([      1.056,      -1.008])], ('lemon', 'orange', 'pear', 'garlic', 'tomato'))    
    #min_time, best_path_coords, best_path_names = find_shortest_path(fruits_list, fruits_true_pos, aruco_true_pos, matrix)
    #print(min_time, best_path_coords, best_path_names, "min_time, best_path_coords, best_path_names")
    while True:
        if fruits_counter < len(best_path_coords)+1:
            if step_counter == 0:
                goal = best_path_coords[fruits_counter+1]
                path = generate_path(robot_pose, goal, matrix)
                fruits_counter += 1
                # print("moving to next fruit")
        else:
            start = False
        if step_counter < len(path):
            waypoint = path[step_counter]
            # print(waypoint, "waypoint1")
            step_counter += 1
        else:
            waypoint = None
            step_counter = 0
        yield waypoint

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
    print(aruco_true_pos, "aruco_true_pos")
    waypoint = None
    global robot_pose
    robot_pose = operate.ekf.robot.state
    path_waypoint_counter = 0
    global matrix

    matrix = create_matrix(fruits_true_pos, aruco_true_pos)
    #print(min_time, best_path_coords, best_path_names, "min_time, best_path_coords, best_path_names")
    #start = False
    
    level1_generatorX =level1_generator()
    #level2_generatorX = level2_generator()
    #print("level2_generatorX")
    path = []
    entry_boundary = None
    search_list = read_search_list()

    for fruit in search_list:
        print(fruit)
        index = fruits_list.index(fruit)
        operate.waypoints.append(fruits_true_pos[index])

    while start:

        robot_pose = operate.ekf.robot.state
        print(operate.waypoints, "waypoints")
    
        if len(operate.waypoints) > 0:
            if robot_pose[1] > 1.2:
                input("break")
            path = generate_path(robot_pose, operate.waypoints[0], matrix)
            if len(path) > 2:
                entry_boundary = path[-2]
            
            print("path", path)
            if path == []:
                time.sleep(2.5)
                dist =  np.sqrt((robot_pose[0]-operate.waypoints[0][0])**2 + (robot_pose[1]-operate.waypoints[0][1])**2)
                print(dist, "dist")
                waypoint = None
                if dist < 0.3:
                    drive_to_point(entry_boundary, operate, robot_pose, move=True, forward=-1)
                    operate.waypoints.pop(0)
                    print("deleting", "w_distance")
                else:

                     drive_to_point(robot_pose+np.array([0,0.05,0]).reshape(3,1), operate, robot_pose, move=True, forward=-1)

            else:
                if len(path) > 0:
                    waypoint = path.pop(0)
      
        if (waypoint is not None):
            print("going to new point")
            #rint(waypoint)
            #input("just enter")
            drive_to_point(waypoint, operate, robot_pose, move=True)
            #drive_to_point((0.1, 0), operate, robot_pose, move=True)
        else:
            pass
        #operate.take_pic()
        #print(robot_pose, "robot_pose")
        operate.update_keyboard()
        operate.record_data()
        operate.save_image()
        operate.detect_target()
        # visualise\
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
    fruits_list, fruits_true_pos, aruco_true_pos = read_true_map(args.map)
    search_list = read_search_list()
    # print_target_fruits_pos(search_list, fruits_list, fruits_true_pos)
    operate_main_loop(fruits_list, fruits_true_pos, aruco_true_pos)