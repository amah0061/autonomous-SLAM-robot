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
# import SLAM components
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
        operate.update_slam(drive_meas)
    ####################################################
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
        operate.update_slam(drive_meas)


    print("Arrived at [{}, {}]".format(waypoint[0], waypoint[1], waypoint[2]))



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

def generate_path(fruits_list, fruits_true_pos, aruco_true_pos, start, goal):
    obstacles = []
    goal = goal.reshape(2,)
    start = start[0:2].reshape(2,)
    print("generating path")
    print(list(fruits_true_pos))
    print(list(aruco_true_pos))
    for fruit in fruits_true_pos:
        obstacles.append(Circle(fruit[0], fruit[1], 0.1))
    for aruco in aruco_true_pos:
        obstacles.append(Circle(aruco[0], aruco[1], 0.3))
    print("obstacles", obstacles)
    print("start", start[0:2])
    print("goal", goal)
    rrtc = RRTC(start=start[0:2], goal=goal, width=2, height=2, obstacle_list=obstacles,
            expand_dis=3.0, path_resolution=1)
    print(rrtc.planning())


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
    generate_path(fruits_list, fruits_true_pos, aruco_true_pos, robot_pose, fruits_true_pos[-1])
    while start:
        robot_pose = operate.ekf.robot.state
        #print(robot_pose)
        #operate.ppi.set_velocity([1, 0], time=2)
        waypoint = operate.update_keyboard()
        if waypoint is not None:
            print(waypoint)
            drive_to_point(waypoint, operate, robot_pose)
        #operate.take_pic()
        #operate.ekf.robot.state = waypoint
        operate.update_slam(measure.Drive(0, 0, 0))
        operate.record_data()
        operate.save_image()
        operate.detect_target()
        # visualise
        operate.draw(canvas, fruits_list, fruits_true_pos)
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