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
# sys.path.insert(0, "{}/slam".format(os.getcwd()))
# from slam.ekf import EKF
# from slam.robot import Robot
# import slam.aruco_detector as aruco


import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# import utility functions
sys.path.insert(0, "util")
from util.pibot import PenguinPi
import util.measure as measure
from pathfinding.core.grid import Grid
from pathfinding.finder.a_star import AStarFinder


class CustomAStarFinder(AStarFinder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def check_neighbors(self, start, end, graph, open_list,
                        open_value=True, backtrace_by=None):
        """
        Find next path segment based on given node
        (or return path if we found the end)

        :param start: start node
        :param end: end node
        :param grid: grid that stores all possible steps/tiles as 2D-list
        :param open_list: stores nodes that will be processed next
        """
        # pop node with minimum 'f' value
        node = open_list.pop_node()
        node.closed = True

        # if reached the end position, construct the path and return it
        # (ignored for bi-directional a*, there we look for a neighbor that is
        #  part of the oncoming path)
        # distance between node and end
        distance = np.sqrt((node.x - end.x)**2 + (node.y - end.y)**2)
        print(distance, "distance")
        if not backtrace_by and distance < 25 and  distance > 15:
            path = backtrace(node)
            path = self.add_additional_point(path, end)
            return path

        # get neighbors of the current node
        neighbors = self.find_neighbors(graph, node)
        for neighbor in neighbors:
            if neighbor.closed:
                # already visited last minimum f value
                continue
            if backtrace_by and neighbor.opened == backtrace_by:
                # found the oncoming path
                if backtrace_by == BY_END:
                    return bi_backtrace(node, neighbor)
                else:
                    return bi_backtrace(neighbor, node)

            # check if the neighbor has not been inspected yet, or
            # can be reached with smaller cost from the current node
            self.process_node(
                graph, neighbor, node, end, open_list, open_value)

        # the end has not been reached (yet) keep the find_path loop running
        return None
    
    def add_additional_point(self, path, end_node):
        if not path:
            return path

        last_point = [path[-1].x, path[-1].y]
        goal_point = (end_node.x, end_node.y)

        # Calculate the vector from the last point to the goal
        vector_to_goal = (goal_point[0] - last_point[0], goal_point[1] - last_point[1])
        distance_to_goal = (vector_to_goal[0]**2 + vector_to_goal[1]**2)**0.5
        print(distance_to_goal, "distance_to_goal")
        # Calculate the new point 0.5 units closer to the goal
        if distance_to_goal > 0:
            scale = 0.5 / distance_to_goal
            new_point = GridNode()
            new_point.x = last_point[0] + vector_to_goal[0] * scale
            new_point.y = last_point[1] + vector_to_goal[1] * scale
        print(path, "path2")
        return path

def read_true_map(fname):
    """Read the ground truth map and output the pose of the ArUco markers and 5 target fruits&vegs to search for

    @param fname: filename of the map
    @return:
        1) list of targets, e.g. ['lemon', 'tomato', 'garlic']
        2) locations of the targets, [[x1, y1], ..... [xn, yn]]
        3) locations of ArUco markers in order, i.e. pos[9, :] = position of the aruco10_0 marker
    """
    with open(fname, 'r') as fd:
        gt_dict = json.load(fd)
        print(gt_dict)
        fruit_list = []
        fruit_true_pos = []
        aruco_true_pos = np.empty([10, 2])

        # remove unique id of targets of the same type
        for key in gt_dict:
            x = gt_dict[key]['x']
            y = gt_dict[key]['y']

            if key.startswith('aruco'):
                if key.startswith('aruco10'):
                    aruco_true_pos[9][0] = x
                    aruco_true_pos[9][1] = y
                else:
                    print(key)
                    marker_id = int(key[5]) - 1
                    aruco_true_pos[marker_id][0] = x
                    aruco_true_pos[marker_id][1] = y
            else:
                fruit_list.append(key[:-2])
                if len(fruit_true_pos) == 0:
                    fruit_true_pos = np.array([[x, y]])
                else:
                    fruit_true_pos = np.append(fruit_true_pos, [[x, y]], axis=0)

        return fruit_list, fruit_true_pos, aruco_true_pos


def read_search_list():
    """Read the search order of the target fruits

    @return: search order of the target fruits
    """
    search_list = []
    with open('search_list_test.txt', 'r') as fd:
        fruits = fd.readlines()

        for fruit in fruits:
            search_list.append(fruit.strip())

    return search_list


def print_target_fruits_pos(search_list, fruit_list, fruit_true_pos):
    """Print out the target fruits' pos in the search order

    @param search_list: search order of the fruits
    @param fruit_list: list of target fruits
    @param fruit_true_pos: positions of the target fruits
    """

    print("Search order:")
    n_fruit = 1
    for fruit in search_list:
        for i in range(len(fruit_list)): # there are 5 targets amongst 10 objects
            if fruit == fruit_list[i]:
                print('{}) {} at [{}, {}]'.format(n_fruit,
                                                  fruit,
                                                  np.round(fruit_true_pos[i][0], 1),
                                                  np.round(fruit_true_pos[i][1], 1)))
        n_fruit += 1


def clamp_angle(rad_angle=0, min_value=-np.pi, max_value=np.pi):
	"""
    This code is taken from the Week 6 Notebook
	Restrict angle to the range [min, max]
	:param rad_angle: angle in radians
	:param min_value: min angle value
	:param max_value: max angle value
	"""

	if min_value > 0:
		min_value *= -1

	angle = (rad_angle + max_value) % (2 * np.pi) + min_value

	return angle


def get_angle_robot_to_goal(robot_state=np.zeros(3), goal=np.zeros(3)):
	"""
    This code is taken from the Week 6 Notebook
	Compute angle to the goal relative to the heading of the robot.
	Angle is restricted to the [-pi, pi] interval
	:param robot_state: 3D vector (x, y, theta) representing the current state of the robot
	:param goal: 3D Cartesian coordinates of goal location
	"""

	if goal.shape[0] < 3:
		goal = np.hstack((goal, np.array([0])))

	x_goal, y_goal,_ = goal
	x, y, theta = robot_state
	x_diff = x_goal - x
	y_diff = y_goal - y

	alpha = clamp_angle(np.arctan2(y_diff, x_diff) - theta)

	return alpha

def update_state(old_state, v=0, omega=0, dt=0.02):
    """
    Update the PenguiPi state
    :param v: Linear velocity (m/s)
    :param omega: Angular velocity (radians/s)
    :param dt: Delta time, i.e., time elapse since last state update
    """        
    '''    
    # Set control signals within admisible bounds
    v = np.clip(v, -self.max_linear_velocity, self.max_linear_velocity)
    omega = np.clip(omega, -self.max_angular_velocity, self.max_angular_velocity)'''
    x = old_state[0]
    y = old_state[1]
    theta = old_state[2]

    if omega == 0:
        next_x = x + np.cos(theta)*v*dt
        next_y = y + np.sin(theta)*v*dt
        next_theta = theta
    else:
        R = v / omega
        next_theta = theta + omega*dt
        next_theta = (next_theta + np.pi) % (2 * np.pi) - np.pi # clamp theta to [-pi, pi]
        next_x = x + R * (-np.sin(theta) + np.sin(next_theta))
        next_y = y + R * (np.cos(theta) - np.cos(next_theta))

    updated_state = [next_x, next_y, next_theta]

    return updated_state

# Waypoint navigation
# the robot automatically drives to a given [x,y] coordinate
# note that this function requires your camera and wheel calibration parameters from M2, and the "util" folder from M1
# fully automatic navigation:
# try developing a path-finding algorithm that produces the waypoints automatically


def drive_to_point(waypoint, operate, robot_pose):
    fileS = "calibration/param/scale.txt"
    scale = np.loadtxt(fileS, delimiter=',')
    fileB = "calibration/param/baseline.txt"
    baseline = np.loadtxt(fileB, delimiter=',')

    ####################################################
    # TODO: replace with your codes to make the robot drive to the waypoint
    # One simple strategy is to first turn on the spot facing the waypoint,
    # then drive straight to the way point

    wheel_vel = 30  # tick

    # 1. Calculate the required angle to turn
    dx = waypoint[0] - robot_pose[0]
    dy = waypoint[1] - robot_pose[1]
    
    # Calculate the angle to the waypoint relative to the positive x-axis
    angle_to_waypoint = np.arctan2(dy, dx)
    
    # Calculate the angle difference between the robot's current heading and the desired heading
    # robot_pose[2] is the robot's current orientation (theta)
    angle_diff = angle_to_waypoint - robot_pose[2]
    
    # Normalize the angle difference to be within [-pi, pi]
    angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
    
    # 2. Calculate the time needed to turn
    # The angular velocity of the robot turning on the spot
    # A positive wheel_vel means turning right, negative means turning left
    # The baseline is the distance between the wheels
    # The scale is the conversion from ticks/s to mm/s
    angular_velocity = (wheel_vel * scale * 2) / baseline  # rad/s
    turn_time = abs(angle_diff) / angular_velocity
    
    # Determine the direction of turn (left or right)
    turn_direction = 1 if angle_diff > 0 else -1
    
    # turn towards the waypoint
    print("Turning for {:.2f} seconds".format(turn_time[0]))
    if turn_time[0] != 0:
        lv, rv = operate.pibot.set_velocity([0, turn_direction], turning_tick=wheel_vel, time=turn_time[0])
        drive_meas = measure.Drive(lv, -rv, turn_time[0])
        operate.update_slam(drive_meas)

    # 3. Calculate the distance to the waypoint
    distance = np.sqrt(dx**2 + dy**2)
    
    # 4. Calculate the time needed to drive straight
    # The linear velocity of the robot driving straight
    linear_velocity = wheel_vel * scale  # mm/s
    drive_time = distance / linear_velocity

    # after turning, drive straight to the waypoint
    print("Driving for {:.2f} seconds".format(drive_time[0]))
    if drive_time[0] != 0:
        lv, rv = operate.pibot.set_velocity([1, 0], tick=wheel_vel, time=drive_time[0])
        drive_meas = measure.Drive(lv, -rv, drive_time[0])
        #operate.update_slam(drive_meas)
        state_vector = operate.ekf.get_state_vector()[3:]
        waypoint = np.array([waypoint[0], waypoint[1], angle_to_waypoint[0]]).reshape(3,1)
        #print("state_vector", state_vector)
        new_v = np.vstack((waypoint, state_vector.reshape(-1, 1)))
        #print("new_v", new_v)
        operate.ekf.set_state_vector(new_v)
    ####################################################
    """
    angle_diff = waypoint[2] - angle_to_waypoint
    angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
    turn_time = abs(angle_diff) / angular_velocity
    
    # Determine the direction of turn (left or right)
    turn_direction = 1 if angle_diff > 0 else -1
    
    # turn towards the waypoint
    print("Turning for {:.2f} seconds".format(turn_time[0]))
    if turn_time[0] != 0:
        lv, rv = operate.pibot.set_velocity([0, turn_direction], turning_tick=wheel_vel, time=turn_time[0])
        drive_meas = measure.Drive(lv, -rv, turn_time[0])
        operate.update_slam(drive_meas)"""


    print("Arrived at [{}, {}]".format(waypoint[0], waypoint[1]))



def drive_to_point2(waypoint, robot_pose):
    # imports camera / wheel calibration parameters 
    """    fileS = "calibration/param/scale.txt"
        scale = np.loadtxt(fileS, delimiter=',')
        fileB = "calibration/param/baseline.txt"
        baseline = np.loadtxt(fileB, delimiter=',')"""
    
    ####################################################
    # TODO: replace with your codes to make the robot drive to the waypoint
    # One simple strategy is to first turn on the spot facing the waypoint,
    # then drive straight to the way point

    K_pv = float(input("K")) 
    K_pw = float(input("W")) 
    K_theta = -0.3
    threshold_dist = 0.01
    threshold_angle = 0.01 
    dt = float(input("t")) 
    # robot_pose is a vector of [x,y,theta]'
    states = []
    while True:
        dx= waypoint[0] - robot_pose[0]
        dy= waypoint[1] - robot_pose[1]
        distance_to_goal = np.sqrt(dy**2+dx**2)   
        desired_heading = get_angle_robot_to_goal(robot_pose, waypoint)
        theta_error = clamp_angle(waypoint[2] - robot_pose[2])  

        v_k = K_pv * distance_to_goal
        w_k = K_pw * desired_heading #+ K_theta * theta_error
        print("errors", distance_to_goal, theta_error)
        robot_pose = update_state(robot_pose, v_k, w_k, dt)
        if (distance_to_goal < threshold_dist) and (desired_heading < threshold_angle): #and (abs(theta_error) < threshold_angle):
            break
        states.append([v_k[0], w_k[0]])
    return states, dt
    ####################################################




def get_robot_pose():
    ####################################################
    # TODO: replace with your codes to estimate the pose of the robot
    # We STRONGLY RECOMMEND you to use your SLAM code from M2 here

    # update the robot pose [x,y,theta]
    
    ####################################################

    return robot_pose

# main loop



def get_waypoint():
    uInput = input("Add a new waypoint? [Y/N]")
    if uInput == 'N':
       return
    x,y = 0.0,0.0
    x = input("X coordinate of the waypoint: ")
    try:
        x = float(x)
    except ValueError:
        print("Please enter a number.")
        pass
    y = input("Y coordinate of the waypoint: ")
    try:
        y = float(y)
    except ValueError:
        print("Please enter a number.")
        pass
    
    t = input("t coordinate of the waypoint: ")
    try:
        t = float(t)
    except ValueError:
        print("Please enter a number.")
        pass
    waypoint = [x,y, t]
    return np.array(waypoint)


def example_of_rrtc():
    import numpy as np
    import plotly.graph_objects as go

    #Set parameters
    goal = np.array([14.0, 1.0])
    start = np.array([1.0, 1.0])

    all_obstacles = [Circle(11.5, 5, 2), Circle(4.5, 2.5, 2),
                    Circle(4.8, 8, 2.5)]


    rrtc = RRTC(start=start, goal=goal, width=16, height=10, obstacle_list=all_obstacles,
            expand_dis=3.0, path_resolution=1)

    animate_path_rrtc(rrtc)



def create_matrix(fruits_true_pos, aruco_true_pos, start, goal):
    scale_factor = 100  # 1 meter = 100 centimeters
    goal = [0.4, -1.1]
    # Define the offset to handle negative coordinates
    offset = 1.2 * scale_factor  # Convert -1.2 to 0
    buffer_radius = 13    # Scale and offset the start and goal positions
    start_cm = (int(start[0] * scale_factor + offset), int(start[1] * scale_factor + offset))
    goal_cm = (int(goal[0] * scale_factor + offset), int(goal[1] * scale_factor + offset))
    print("start_cm", start_cm)
    print("goal_cm", goal_cm)
    # Determine the grid size based on the maximum extent of the positions
    max_x = max([pos[0] for pos in fruits_true_pos + aruco_true_pos] + [start[0], goal[0]]) * scale_factor + offset
    max_y = max([pos[1] for pos in fruits_true_pos + aruco_true_pos] + [start[1], goal[1]]) * scale_factor + offset
    grid_width = int(max_x) + 1
    grid_height = int(max_y) + 1
    matrix = [[1 for _ in range(grid_width)] for _ in range(grid_height)]
    
    # Mark obstacles in the grid
    for fruit in fruits_true_pos:
        x, y = int(fruit[0] * scale_factor + offset), int(fruit[1] * scale_factor + offset)
        for dx in range(-buffer_radius, buffer_radius + 1):
            for dy in range(-buffer_radius, buffer_radius + 1):
                if dx**2 + dy**2 <= buffer_radius**2:  # Check if within buffer radius
                    if 0 <= x + dx < grid_width and 0 <= y + dy < grid_height:
                        matrix[y + dy][x + dx] = 0  # Mark as obstacle

    for aruco in aruco_true_pos:
        x, y = int(aruco[0] * scale_factor + offset), int(aruco[1] * scale_factor + offset)
        for dx in range(-buffer_radius, buffer_radius + 1):
            for dy in range(-buffer_radius, buffer_radius + 1):
                if dx**2 + dy**2 <= buffer_radius**2:  # Check if within buffer radius
                    if 0 <= x + dx < grid_width and 0 <= y + dy < grid_height:
                        matrix[y + dy][x + dx] = 0  # Mark as obstacle
    return matrix


def generate_path(fruits_list, fruits_true_pos, aruco_true_pos, start, goal):
    # Convert positions from meters to centimeters
    scale_factor = 100  # 1 meter = 100 centimeters
    #goal = [0.4, -1.1]
    # Define the offset to handle negative coordinates
    offset = 1.2 * scale_factor  # Convert -1.2 to 0
    start_cm = (int(start[0] * scale_factor + offset), int(start[1] * scale_factor + offset))
    goal_cm = (int(goal[0] * scale_factor + offset), int(goal[1] * scale_factor + offset))
    # Scale and offset the start and goal positions
    # Create a grid with all cells walkable
    matrix = create_matrix(fruits_true_pos, aruco_true_pos, start, goal)

    #print(matrix)
    # Create a Grid instance
    grid = Grid(matrix=matrix)
    # Set start and goal nodes
    start_node = grid.node(*start_cm)
    goal_node = grid.node(*goal_cm)

    # Create an A* finder instance
    finder = CustomAStarFinder(diagonal_movement=DiagonalMovement.always)

    # Find the path
    path, _ = finder.find_path(start_node, goal_node, grid)

    # Convert path to the required format
    path = [((x - offset) / scale_factor, (y - offset) / scale_factor) for x, y in path]  # Convert back to meters

    print("Path found:", path)
    return path


def operate_main_loop(args, fruits_list, fruits_true_pos, aruco_true_pos):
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

    operate = Operate(args)
    operate.ekf_on = True
    operate.initialize_landmarks(aruco_true_pos)
    waypoint = np.array([0, 0, 0])
    robot_pose = operate.ekf.robot.state
    fruits_counter = 0
    path = []
    path_waypoint_counter = 0
    while start:
        robot_pose = operate.ekf.robot.state
        if path_waypoint_counter == len(path):
            path = generate_path(fruits_list, fruits_true_pos, aruco_true_pos, robot_pose, fruits_true_pos[fruits_counter])
            fruits_counter += 1
            if fruits_counter == len(fruits_true_pos):
                fruits_counter = 0
                start = False
            path_waypoint_counter = 0
            print(path, "path")
        if len(path) != 0:
            drive_to_point(path[path_waypoint_counter], operate, robot_pose)
        path_waypoint_counter += 1
        print(robot_pose, "robo pose")
        #operate.ppi.set_velocity([1, 0], time=2)
        waypoint = operate.update_keyboard()
        if waypoint is not None:
            print(waypoint)
            drive_to_point(waypoint, operate, robot_pose)
        #operate.take_pic()
        #operate.ekf.robot.state = waypoint
        #operate.update_slam(measure.Drive(0, 0, 0))
        operate.record_data()
        operate.save_image()
        operate.detect_target()
        # visualise
        operate.draw(canvas, fruits_list, fruits_true_pos, path)
        pygame.display.update()
        #waypoint = get_waypoint()
        

        
       
    """
    while start:
        robot_pose = operate.ekf.robot.state
        print(robot_pose.T)
        operate.take_pic()
        start = time.time()
        waypoint = get_waypoint()
        instructions, dt = drive_to_point(waypoint, operate.pibot,robot_pose)
        operate.ekf_on = True
        operate.record_data()
        operate.save_image()
        operate.detect_target()
        # visualise
        operate.draw(canvas)
        pygame.display.update()
        for i in instructions:
            s =time.time()
            operate.command["motion"] = i
            #operate.update_keyboard()
            operate.robot.drive(operate.command["motion"])
            time.sleep(dt)
        operate.pibot.set_velocity(
                    [0,0])
        #if operate.command["motion"] == [0, 0]:
        """


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=str, default='M3_prac_map_full.txt') # change to 'M4_true_map_part.txt' for lv2&3
    parser.add_argument("--ip", metavar='', type=str, default='192.168.50.1')
    parser.add_argument("--port", metavar='', type=int, default=8080)
    parser.add_argument("--calib_dir", type=str, default="calibration/param/")
    parser.add_argument("--save_data", action='store_true')
    parser.add_argument("--play_data", action='store_true')
    parser.add_argument("--yolo_model", default='YOLO/model/yolov8_model.pt')
    args, _ = parser.parse_known_args()
    #ppi = PenguinPi(args.ip,args.port)

    # read in the true map
    fruits_list, fruits_true_pos, aruco_true_pos = read_true_map(args.map)
    search_list = read_search_list()
    print_target_fruits_pos(search_list, fruits_list, fruits_true_pos)
    operate_main_loop(args, fruits_list, fruits_true_pos, aruco_true_pos)