import logging
import argparse
import json
import time
import numpy as np

from pathfinding.core.diagonal_movement import DiagonalMovement

from reading_inputs import read_search_list
from operate import Operate
from vector_helpers import get_distance_robot_to_goal, get_angle_between_points, clamp_angle
import util.measure as measure


class Navigate:
    def __init__(self, args):
        # Accept argparse.Namespace or dict
        if hasattr(args, '__dict__'):
            args_dict = vars(args)
        else:
            args_dict = args
        for key, value in args_dict.items():
            setattr(self, key, value)


        # Motion control
        self.turning_wheel_vel = 20
        self.driving_wheel_vel = 20

        # Pathfinding/grid
        self.astar_scale_factor = 100
        self.x_distance_from_origin_m = 1.2
        self.y_distance_from_origin_m = 1.2
        self.aruco_buffer_m = 0.2  # buffer radius around fruits/aruco
        self.fruit_buffer_navigation_m = 0.2  # for small matrix variant
        self.fruit_buffer_collection_m = 0.2  # for small matrix variant
        self.allow_diagonal_movement = DiagonalMovement.never  # DiagonalMovement.never in use
        self.polyline_epsilon_ratio = 0.05  # cv2.approxPolyDP epsilon factor
        self.max_path_length_m = 0.15
        self.update_robot_pose_while_moving = [0, 0]
        self.target_cluster_distance_m = 0.25  # merge threshold in TargetPoseEst

        # SLAM / markers
        self.aruco_marker_length_m = 0.07
        self.aruco_cube_length_m = 0.08
        # TODO
        self.camera_distance_from_robot_center_m = 0

        # Creating SLAM
        self.waypoint_distance_m = 0.1

        # file paths and names
        match self.level:
            case 1:
                self.slam_file = "slam_manual_{}.txt"
                self.targets_file = "targets_manual_{}.txt"
            case 2:
                self.slam_file = "slam_auto_{}.txt"
                self.targets_file = "targets_auto_{}.txt"
            case 3:
                self.slam_file = "slam_auto_{}.txt"
                self.targets_file = "targets_auto_{}.txt"
        self.level_1_outputs = "level1Outputs/"
        self.level_2_outputs = "level2Outputs/"
        self.level_3_outputs = "level3Outputs/"
        self.calibration_dir = 'calibration/param/'
        self.yolo_model_path = 'YOLO/model/yolov8_model.pt'
        self.search_list_filename = 'shopping_list.txt'
        self.search_targets = read_search_list(self.search_list_filename)

        # Vision / detector
        

        # Target physical dimensions (width, depth, height in meters)
        self.target_dimensions_m = {
            'orange': [0.075, 0.075, 0.076],
            'lemon': [0.072, 0.05, 0.05],
            'pear': [0.08, 0.08, 0.105],
            'tomato': [0.069, 0.070, 0.065],
            'capsicum': [0.083, 0.084, 0.1],
            'potato': [0.097, 0.069, 0.06],
            'pumpkin': [0.08, 0.08, 0.072],
            'garlic': [0.06, 0.061, 0.078],
        }

        self.max_detection_distance_m = 0.3

        # Initialize Operate (existing class handles play_data/device)
        self.operate = Operate(args)

        # Load calibration (fallback to txt if json absent)
        try:
            self.scale = json.load(open(self.calibration_dir + 'scale.json'))
        except Exception:
            try:
                self.scale = {0.0: float(np.loadtxt(self.calibration_dir + 'scale.txt', delimiter=','))}
            except Exception:
                self.scale = {0.0: 1.0}
        try:
            self.baseline = json.load(open(self.calibration_dir + 'baseline.json'))
        except Exception:
            try:
                self.baseline = {0.0: float(np.loadtxt(self.calibration_dir + 'baseline.txt', delimiter=','))}
            except Exception:
                self.baseline = {0.0: 0.1}
        # Setting up somethings for internal functions
    
    def start(self):
        canvas, start = start_display()
        self.operate.ekf_on = True

        if self.level == 1:
            self.level1()
        elif self.level == 2:
            self.level2()
        elif self.level == 3:
            self.level3()
    
    def level1(self):
        if self.stage == 1:
            self.save_data(slam=True, targets=True)
        elif self.stage == 2:
            targets, markers = read_true_map(self.level_1_outputs + "targets.txt")
            self.operate.initialize_landmarks(markers)
            self.targets = targets
            self.navigateToTargets()

    def level2(self):
        if self.stage == 1:
            self.save_data(slam=True, targets=False)
        elif self.stage == 2:
            _, markers = read_true_map(self.level_2_outputs + "targets.txt")
            self.operate.initialize_landmarks(markers)
            self.navigateToTargets()

    def level3(self):
        self.navigateMapBlindly()
        self.navigateToTargets()
    

    def navigateToTargets(self):
        shortest_path = find_shortest_path_brute_force(self.targets, self.markers, self.search_targets)
        for waypoint in shortest_path:
            path = generate_path(waypoint, self.search_targets, self.matrix)
            self.drive_to_point(waypoint)


    def navigateMapBlindly(self, point):
        # set up a grid of key points the robot has to go to with distance defined earlier
        blind_key_points = []
        for i in range(self.grid_width):
            for j in range(self.grid_height):
                blind_key_points.append([i * self.waypoint_distance_m, j * self.waypoint_distance_m])
        # go to each key point
        blind_waypoints = np.array(blind_key_points)
        for point in blind_waypoints:
            self.drive_to_point(waypoint=point)

    def drive_to_point(self, waypoint, move=True,  reverse=False):
        robot_pose = self.operate.ekf.robot.state
        # this flag checks if we should update robot pose after each of the 3 steps

        turn_time, turn_direction = self.estimate_turn_time(waypoint, robot_pose)
        # turn towards the waypoint
        logging.info("Turning for {:.2f} seconds".format(turn_time))
        lv, rv = self.operate.pibot.set_velocity([0, turn_direction], turning_tick=self.turning_wheel_vel, time=turn_time)
        turn_meas = measure.Drive(lv, -rv, turn_time)
        self.operate.update_functions(turn_meas)

        if self.update_robot_pose_while_moving[0]:
            robot_pose = self.operate.ekf.robot.state

        # after turning, drive straight to the waypoint
        drive_time = self.estimate_drive_time(waypoint, robot_pose)
        logging.info("Driving for {:.2f} seconds".format(drive_time))
        lv, rv = self.operate.pibot.set_velocity([-2*reverse + 1, 0], tick=self.driving_wheel_vel, time=drive_time)
        drive_meas = measure.Drive(lv, -rv, drive_time)
        self.operate.update_functions(drive_meas)

        if self.update_robot_pose_while_moving[1]:
            robot_pose = self.operate.ekf.robot.state

        # turning to face correct way
        turn_time, turn_direction = self.estimate_align_time(waypoint, robot_pose)
        lv, rv = self.operate.pibot.set_velocity([0, turn_direction], turning_tick=self.turning_wheel_vel, time=turn_time)
        turn_meas = measure.Drive(lv, -rv, turn_time)
        self.operate.update_functions(turn_meas)

        logging.info("Robot thinks it arrived at [{}, {}, {}], robot state says: {}".format(waypoint[0], waypoint[1], waypoint[2], self.operate.ekf.robot.state))
        #print("Arrived at [{}, {}]".format(waypoint[0], waypoint[1]))
        return drive_time + turn_time

    def estimate_drive_time(self, waypoint, robot_pose):
        distance = get_distance_robot_to_goal(robot_pose, waypoint)
        scale_val = self.scale[min(self.scale.keys(), key=lambda x: abs(x - distance))]
        linear_velocity = self.driving_wheel_vel * scale_val  # mm/s
        drive_time = distance / linear_velocity
        return drive_time

    def estimate_turn_time(self, waypoint, robot_pose):
        angle_diff = get_angle_between_points(robot_pose, waypoint)
        baseline_val = self.baseline[min(self.baseline.keys(), key=lambda x: abs(x - angle_diff))]
        angular_velocity = max(1e-6, (self.turning_wheel_vel * 2) / baseline_val)  # rad/s (fallback)
        turn_direction = 1 if angle_diff > 0 else -1
        turn_time = abs(angle_diff) / angular_velocity
        return turn_time, turn_direction

    def estimate_align_time(self, waypoint, robot_pose):
        angle_diff = clamp_angle(waypoint[2] - robot_pose[2])
        baseline_val = self.baseline[min(self.baseline.keys(), key=lambda x: abs(x - angle_diff))]
        turn_direction = 1 if angle_diff > 0 else -1
        angular_velocity = max(1e-6, (self.turning_wheel_vel * 2) / baseline_val)
        turn_time = abs(angle_diff) / angular_velocity
        return turn_time, turn_direction
    
    def estimate_move_time(self, waypoint, robot_pose):
        if waypoint.shape[0] < 3 or waypoint[2] is False:
            waypoint[2] = robot_pose[2]
        drive_time = self.estimate_drive_time(waypoint, robot_pose)
        turn_time_to_heading = self.estimate_turn_time(waypoint, robot_pose)
        turn_time_to_waypoint = self.estimate_align_time(waypoint, robot_pose)
        return drive_time + turn_time_to_heading + turn_time_to_waypoint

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
    parser.add_argument("--stage", type=int, default=1)
    args, _ = parser.parse_known_args()

    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    nav = Navigate(args)
    # For this task, just ensure it runs without errors
    nav.start()