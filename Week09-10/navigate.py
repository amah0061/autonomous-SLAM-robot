import logging
import argparse
import json
import time
import numpy as np
from pathfinding.core.diagonal_movement import DiagonalMovement
from pathfinding.core.grid import Grid
from reading_inputs import read_search_list, read_true_map, read_split_ground_truth_maps, parse_true_map
from operate import Operate
from vector_helpers import get_distance_robot_to_goal, get_angle_between_points, clamp_angle
import util.measure as measure
from TargetPoseEst import TargetPoseEst
from pathGenerator import pathGenerator
import pygame
import os
import util.DatasetHandler as dh
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import signal
import sys
import time
from calibration.wheel_calibration import calibrateBaseline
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
        self.driving_wheel_vel = 80
        self.aruco_max_dist = 1
        # running
        self.reps_for_fixing_pose = [1, 1, 1]
        self.number_of_spins = 16

        # Pathfinding/grid
        self.astar_scale_factor = args.astar_scale_factor
        self.x_distance_from_origin_m = args.x_distance_from_origin_m
        self.y_distance_from_origin_m = args.y_distance_from_origin_m
        self.grid_width = args.grid_width
        self.grid_height = args.grid_height
        self.aruco_buffer_m = args.aruco_buffer_m # buffer radius around fruits/aruco
        self.fruit_buffer_navigation_m = args.fruit_buffer_navigation_m # for small matrix variant
        self.fruit_buffer_collection_m = args.fruit_buffer_collection_m # for small matrix variant
        self.polyline_epsilon_ratio = args.polyline_epsilon_ratio # cv2.approxPolyDP epsilon factor in cm
        self.max_path_length_m = args.max_path_length_m
        self.update_robot_pose_while_moving = args.update_robot_pose_while_moving
        self.target_cluster_distance_m = args.target_cluster_distance_m # merge threshold in TargetPoseEst
        self.boundary_safe_buffer_m = args.boundary_safe_buffer_m
        self.robot_safe_buffer_m = args.robot_safe_buffer_m
        self.max_detection_distance_m = args.max_detection_distance_m
        self.fov_degrees = args.fov_degrees
        self.aruco_min_dist = args.aruco_min_dist
        self.aruco_max_dist = args.aruco_max_dist
        self.target_min_dist = args.target_min_dist
        self.target_max_dist = args.target_max_dist

        self.allow_diagonal_movement = DiagonalMovement.never  # DiagonalMovement.never in use
        self.initial_buffers = (self.aruco_buffer_m, self.fruit_buffer_navigation_m, self.fruit_buffer_collection_m)
        # SLAM / markers
        self.aruco_marker_length_m = args.aruco_marker_length_m
        self.aruco_cube_length_m = args.aruco_cube_length_m
        self.camera_distance_from_robot_center_m = args.camera_distance_from_robot_center_m
        self.pos_on = True

        # grids
        self.aruco_grid = None
        self.obstacle_grid = None
        self.collection_grid = None

        # Creating SLAM
        self.waypoint_distance_m = 0.1

        # file paths and names
        self.output = dh.OutputWriter("lab_output/")
        match self.level:
            case 1:
                self.slam_file = "slam_manual_{}.txt"
                self.targets_file = "targets_manual_{}.txt"
                self.output = dh.OutputWriter("level1Outputs/")
            case 2:
                self.slam_file = "slam_auto_{}.txt"
                self.targets_file = "targets_auto_{}.txt"
                self.output = dh.OutputWriter("level2Outputs/")
            case 3:
                self.slam_file = "slam_auto_{}.txt"
                self.targets_file = "targets_auto_{}.txt"
                self.output = dh.OutputWriter("level3Outputs/")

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

        self.max_detection_distance_m = 0.5
        self.operate = Operate(self, args, self.camera_distance_from_robot_center_m, self.aruco_marker_length_m, self.aruco_cube_length_m, self.max_detection_distance_m)
        self.path_generator = pathGenerator(self, 
                                            self.grid_width,
                                            self.grid_height,
                                            self.x_distance_from_origin_m,
                                            self.y_distance_from_origin_m,
                                            self.polyline_epsilon_ratio, 
                                            self.max_path_length_m,
                                            self.astar_scale_factor,
                                            self.aruco_buffer_m,
                                            self.fruit_buffer_navigation_m,
                                            self.fruit_buffer_collection_m,
                                            self.allow_diagonal_movement,
                                            self.max_detection_distance_m,
                                            self.fov_degrees,
                                            self.aruco_min_dist,
                                            self.aruco_max_dist,
                                            self.target_min_dist,
                                            self.target_max_dist)
        # Initialize Operate (existing class handles play_data/device)
        
        self.current_target = None
        self.current_path = np.array([])
        self.targets = {}
        self.markers = {}
        self.last_path = np.array([])
        # Load calibration (fallback to txt if json absent)
        self.scaleSingle = float(np.loadtxt(self.calibration_dir + 'scale.txt', delimiter=','))
        self.baselineSingle = float(np.loadtxt(self.calibration_dir + 'baseline.txt', delimiter=','))
        self.scale = json.load(open(self.calibration_dir + 'scale.json'))
        self.baseline = json.load(open(self.calibration_dir + 'baseline.json'))
        self.target_est_final = {}
        # Setting up somethings for internal functions
        #read it f
        self.current_run = self.output.get_run_number()   

    
    def start(self):
        self.start_display()

        if self.level == 1:
            self.level1()
        elif self.level == 2:
            self.level2()
        elif self.level == 3:
            self.level3()
        elif self.level == 0:
            self.operate.target_est = {'garlic_0': {'y': np.float64(0.08261046349116162), 'x': np.float64(0.5212770672988345)}, 'lemon_1': {'y': np.float64(0.4403660108882959), 'x': np.float64(-0.21585136624735046)}}
            self.operate.ekf.markers = np.array([[   0.020353,    -0.48783,    -0.86761],
                                [     0.7841,     0.54281,    0.041353]])
            self.operate.ekf.taglist = [6,2, 9]
            self.update_functions(None)
            self.path_generator.update_aruco_matrix()
            self.path_generator.update_obstacle_matrix()
            self.path_generator.grid = Grid(matrix=self.path_generator.obstacle_matrix)
            waypoints, target_keys, aruco_markers = self.path_generator.find_waypoints_for_target_aruco_visibility(
                self.operate.target_est, 
                self.operate.ekf.markers,
                self.operate.ekf.taglist,
                target_list=None
            )
            self.current_target = waypoints[0]
            self.update_functions(None)
            #python navigate.py --level 0 --stage 1 --play_data
        elif self.level == 5:
            print("\n[Navigation Parameters]")
            print(f"  astar_scale_factor = {self.astar_scale_factor}")
            print(f"  x_distance_from_origin_m = {self.x_distance_from_origin_m}")
            print(f"  y_distance_from_origin_m = {self.y_distance_from_origin_m}")
            print(f"  grid_width = {self.grid_width}")
            print(f"  grid_height = {self.grid_height}")
            print(f"  aruco_buffer_m = {self.aruco_buffer_m}")
            print(f"  fruit_buffer_navigation_m = {self.fruit_buffer_navigation_m}")
            print(f"  fruit_buffer_collection_m = {self.fruit_buffer_collection_m}")
            print(f"  allow_diagonal_movement = {self.allow_diagonal_movement}")
            print(f"  polyline_epsilon_ratio = {self.polyline_epsilon_ratio}")
            print(f"  max_path_length_m = {self.max_path_length_m}")
            print(f"  update_robot_pose_while_moving = {self.update_robot_pose_while_moving}")
            print(f"  target_cluster_distance_m = {self.target_cluster_distance_m}")
            print(f"  boundary_safe_buffer_m = {self.boundary_safe_buffer_m}")
            print(f"  robot_safe_buffer_m = {self.robot_safe_buffer_m}")
            print(f"  initial_buffers = {self.initial_buffers}")
            print(f"  aruco_marker_length_m = {self.aruco_marker_length_m}")
            print(f"  aruco_cube_length_m = {self.aruco_cube_length_m}")
            print(f"  camera_distance_from_robot_center_m = {self.camera_distance_from_robot_center_m}")
            print(f"  max detection distance (m) = {self.max_detection_distance_m}")
            print(f"  FOV (degrees) = {self.fov_degrees}")


    def level1(self):
        if self.stage == 1:
            self.pos_on = False
            while True:
                self.update_functions(None)
                self.navigateToTargets()

            self.save_map_data(slam=True, targets=True)
        elif self.stage == 2:
            markers, targets = self.output.read_map(self.slam_file, self.targets_file, self.current_run)
            self.operate.initialize_landmarks(markers)
            self.targets = targets
            self.navigateToTargets()

    def level2(self):
        if self.stage == 1:
            while True:
                self.update_functions(None)
            self.save_map_data(slam=True, targets=False)
        elif self.stage == 2:
            markers = self.output.read_map(self.slam_file, self.targets_file, self.current_run)
            self.operate.initialize_landmarks(markers)
            self.navigateToTargets()

    def level3(self):
        if self.stage == 1:
            self.update_functions(None)
            self.navigateMapBlindly()
            self.check_the_unsure()
            #self.navigateToObjects()
            self.save_map_data(slam=True, targets=True)
            self.navigateToTargets()
            
            
        elif self.stage == 2:
            #print(parse_true_map("M3_prac_map_full.txt"))
            markers, self.operate.target_est = parse_true_map("M3_prac_map_full.txt")
            #markers, self.operate.target_est = self.output.read_map(self.slam_file, self.targets_file, self.current_run)
            #print(self.slam_file, self.targets_file, self.current_run)
            self.operate.initialize_landmarks(markers)
            self.update_functions(None)
            self.check_the_unsure()
            self.navigateToTargets()
    
    def save_map_data(self, slam, targets):
        self.output.write_map(self.operate.ekf, self.operate.target_est, self.slam_file, self.targets_file)

    '''def navigateToObjects(self):
        waypoints = path_generator.find_waypoints_for_target_aruco_visibility(
        target_est=target_est,
        aruco_markers=aruco_markers
        # All other parameters use defaults: fov_degrees=65, aruco_min_dist=20, etc.
        )
        for waypoint in waypoints:
            self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint)
            self.current_target = waypoint
            while self.current_path.shape[0] > 0:
                self.drive_to_point(self.current_path[0])
                self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint)
            current_target_est = self.operate.target_pos_est.read_img(self.operate.img, self.operate.ekf.robot.state, {}, {})
            for name, target in current_target_est.items():
                self.target_est_final[name] = target

        self.end_state()'''

    def navigateToTargets(self):
        #min_time, shortest_path, target_names = self.path_generator.find_shortest_path_brute_force(self.operate.ekf.robot.state, self.search_targets, self.operate.target_est)
        targets = []
        object_names = []
        for object in self.operate.target_est.keys():
            #strip the _X from the object
            object2 = object.split("_")[0]
            if object2 in self.search_targets:
                self.search_targets.remove(object2)
                object_names.append(object2)
                targets.append([self.operate.target_est[object]["x"], self.operate.target_est[object]["y"]])
        
        for waypoint in targets:
            self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint, going_to="collection")
            '''if self.current_path is None:
                logging.info("current path is None")
                aruco_buffer = self.aruco_buffer_m
                fruit_buffer_nav = self.fruit_buffer_navigation_m
                fruit_buffer_collect = self.fruit_buffer_collection_m
                while self.aruco_buffer_m > 0.02 and self.current_path is None:
                    self.aruco_buffer_m -= 0.01
                    self.fruit_buffer_navigation_m -= 0.01
                    self.fruit_buffer_collection_m -= 0.01
                    self.update_functions(None)
                    self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint, going_to ="collection")
                self.aruco_buffer_m = aruco_buffer
                self.fruit_buffer_navigation_m = fruit_buffer_nav
                self.fruit_buffer_collection_m = fruit_buffer_collect'''

            self.current_target = waypoint
            self.update_functions(None)
            while self.current_path.shape[0] > 0:
                self.drive_to_point(self.current_path[0])
                self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint, going_to="collection")
                self.update_functions(None)
            self.operate.notification = f"Arrived at {object_names[0]}"
            #time.sleep(5)
            object_names.pop(0)
            self.drive_to_point(self.operate.ekf.robot.state-(np.array([[0.1,0,0]]).T), reverse=True)
        self.update_functions(None)
        self.end_state()
    

    def update_functions(self, drive_meas):
        self.operate.update_functions(drive_meas)
        self.path_generator.update_aruco_matrix()
        #self.remove_obstacles()
        self.path_generator.update_obstacle_matrix()
        self.path_generator.update_collection_matrix()
        self.path_generator.dump_all_matrices(out_dir=f"matrix_debug/run_{self.current_run}")

    def get_unsure_keys(self, target_est):
        """
        Get a list of all keys in target_est that start with 'unsure'.
        
        Args:
            target_est: dict, target pose estimations
            
        Returns:
            list of strings, keys that start with 'unsure'
        """
        unsure_keys = []
        for key in target_est.keys():
            if key.startswith('unsure'):
                unsure_keys.append(key)
        return unsure_keys

    def end_state(self):
        self.operate.pibot.set_velocity([0, 0])
        while True:
            self.operate.update_functions(None)

    def the_spin(self):
        self.pos_on = True
        angles = np.linspace(0, 2 * np.pi, self.number_of_spins)

        # Turn to each angle in order from 0 to 2*pi
        for angle in angles:
            self.turn_to_point(np.array([0, 0, angle]), self.operate.ekf.robot.state)
        

    def check_the_unsure(self):
        self.operate.target_pos_est.max_detection_distance_m = 0.8
        unsure_keys = self.get_unsure_keys(self.operate.target_est)
        self.path_generator.grid = Grid(matrix=self.path_generator.obstacle_matrix)
        if len(unsure_keys) > 0:
            waypoints, target_keys, aruco_markers = self.path_generator.find_waypoints_for_target_aruco_visibility(
                self.operate.target_est, 
                self.operate.ekf.markers,
                self.operate.ekf.taglist,
                target_list=unsure_keys)
            for key in unsure_keys:
                del self.operate.target_est[key]
            for waypoint, target_key, aruco_marker in zip(waypoints, target_keys, aruco_markers):
                self.operate.notification = f"Moving to {target_key} (ARUCO: {aruco_marker})"
                self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint, going_to="point")
                self.current_target = waypoint
                self.update_functions(None)
                while self.current_path.shape[0] > 0:
                    self.drive_to_point(self.current_path[0])
                    self.update_functions(None)
                    self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint, going_to="point")
                self.turn_to_point(np.array(waypoint), self.operate.ekf.robot.state)
                # do read image
                self.operate.target_est, _ = self.operate.target_pos_est.read_img(self.operate.img, self.operate.ekf.robot.state, self.operate.target_est, self.operate.detected_type_list)
    
    def navigateMapBlindly(self):
        # set up a grid of key points the robot has to go to with distance defined earlier
        self.operate.ekf_on = True
        d = 1.2 - self.boundary_safe_buffer_m - self.robot_safe_buffer_m
        '''blind_key_points = [[d, 0, -np.pi], 
        [-d, 0, 0], 
        [0, 0, 0], 
        [0, d, -np.pi/2], 
        [0, -d, np.pi/2],
        [d, -d, 0],
        [d, d, 0],
        [-d, d, 0],
        [-d, -d, 0]]'''
        blind_key_points = [[d, 0, 0], [d, d, 0], [0, d, 0], [-d, d, 0], [-d, 0, 0], [-d, -d, 0], [0, -d, 0], [d, -d, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, 0.5, 0]]
       
        self.the_spin()
        while len(blind_key_points) > 0:
            print("moving to next waypoint", blind_key_points[0])
            waypoint = blind_key_points[0]
            self.operate.notification = f"Moving to waypoint, {waypoint}"
            self.last_path = self.current_path
            self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint, going_to="scan")

            logging.info("current path %s", self.current_path)
            self.current_target = waypoint
            if self.current_path is None:
                logging.info("current path is None")
                while self.aruco_buffer_m > 0.02 and self.current_path is None:
                    self.aruco_buffer_m -= 0.01
                    self.fruit_buffer_navigation_m -= 0.01
                    self.fruit_buffer_collection_m -= 0.01
                    self.update_functions(None)
                    self.last_path = self.current_path
                    self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint, going_to ="scan")

            while self.current_path.shape[0] > 0:
                self.drive_to_point(self.current_path[0])
                self.update_functions(None)
                if not(type(self.current_path) == str and self.current_path == "start is in obstacle"):
                    self.last_path = self.current_path
                self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint, going_to="scan")
                while type(self.current_path) == str and self.current_path == "start is in obstacle":
                    logging.info("start is in obstacle")
                    self.aruco_buffer_m -= 0.01
                    self.fruit_buffer_navigation_m -= 0.01
                    self.fruit_buffer_collection_m -= 0.01
                    self.update_functions(None)
                    self.current_path = self.path_generator.generate_path(self.operate.ekf.robot.state, waypoint, going_to="scan")
                    print("Escape point: ", self.current_path)
                try:    
                    self.current_path.shape[0]
                except:
                    break
            self.aruco_buffer_m, self.fruit_buffer_navigation_m, self.fruit_buffer_collection_m = self.initial_buffers
            self.operate.notification = f"Arrived at waypoint, {waypoint}"
            self.the_spin()
            #self.check_the_unsure()
            blind_key_points.pop(0)

    def remove_obstacles(self):
        #remove obstacles from self.target_est
        robot_pose = self.operate.ekf.robot.state[:2]  # Get (x, y) only
        updated_target_est = {}

        for fruit, poses in self.operate.target_est.items():
            # Filter out poses where distance is >= 0.3m
            close_poses = []
            target_pos = [poses["x"], poses["y"]]
            distance = np.linalg.norm(robot_pose - target_pos)
            if distance < 0.5:
                updated_target_est[fruit] = poses


        self.operate.target_est = updated_target_est

    def drive_to_point(self, waypoint, move=True,  reverse=False):
        robot_pose = self.operate.ekf.robot.state
        # this flag checks if we should update robot pose after each of the 3 steps

        turn_time, turn_direction = self.estimate_turn_time(waypoint, robot_pose)
        # turn towards the waypoint
        if not reverse:
            for i in range(self.reps_for_fixing_pose[0]):
                logging.info("Turning for {:.2f} seconds".format(turn_time))
                lv, rv = self.operate.pibot.set_velocity([0, turn_direction], turning_tick=self.turning_wheel_vel, time=turn_time)
                turn_meas = measure.Drive(lv, -rv, turn_time)
                self.update_functions(turn_meas)
                robot_pose = self.operate.ekf.robot.state

        for i in range(self.reps_for_fixing_pose[1]):
            # after turning, drive straight to the waypoint
            drive_time = self.estimate_drive_time(waypoint, robot_pose)
            logging.info("Driving for {:.2f} seconds".format(drive_time))
            lv, rv = self.operate.pibot.set_velocity([-2*reverse + 1, 0], tick=self.driving_wheel_vel, time=drive_time)
            drive_meas = measure.Drive(lv, -rv, drive_time)
            self.update_functions(drive_meas)
            robot_pose = self.operate.ekf.robot.state

        # turning to face correct way
        if not reverse:
            for i in range(self.reps_for_fixing_pose[2]):
                turn_time, turn_direction = self.estimate_align_time(waypoint, robot_pose)
                logging.info("Turning to align with waypoint for {:.2f} seconds".format(turn_time))
                lv, rv = self.operate.pibot.set_velocity([0, turn_direction], turning_tick=self.turning_wheel_vel, time=turn_time)
                turn_meas = measure.Drive(lv, -rv, turn_time)
                self.update_functions(turn_meas)
                robot_pose = self.operate.ekf.robot.state

        if waypoint.shape[0] == 2:
            logging.info("Robot thinks it arrived at [{}, {}], robot state says: {}".format(waypoint[0], waypoint[1], self.operate.ekf.robot.state))
        else:
            logging.info("Robot thinks it arrived at [{}, {}, {}], robot state says: {}".format(waypoint[0], waypoint[1], waypoint[2], self.operate.ekf.robot.state))
        return drive_time + turn_time

    def estimate_drive_time(self, waypoint, robot_pose):
        if robot_pose.shape[0] < 3:
            robot_pose = np.hstack((robot_pose, np.array([0])))
        if waypoint.shape[0] < 3:
            waypoint = np.hstack((waypoint, np.array([0])))
        distance = get_distance_robot_to_goal(robot_pose, waypoint)
        scale_val = self.scale[min(self.scale.keys(), key=lambda x: abs(float(x) - distance))]
        linear_velocity = self.driving_wheel_vel * scale_val  # mm/s
        drive_time = distance / linear_velocity
        return drive_time.item()

    def estimate_turn_time(self, waypoint, robot_pose):
        angle_diff = get_angle_between_points(robot_pose, waypoint)
        baseline_val = self.baseline[min(self.baseline.keys(), key=lambda x: abs(float(x) - angle_diff))]
        angular_velocity = max(1e-6, (self.turning_wheel_vel * self.scaleSingle * 2) / baseline_val)  # rad/s
        turn_direction = 1 if angle_diff > 0 else -1
        turn_time = abs(angle_diff) / angular_velocity
        return turn_time.item(), turn_direction

    def turn_to_point(self, waypoint, robot_pose):
        turn_time, turn_direction = self.estimate_align_time(waypoint, robot_pose)
        logging.info("Turning to align with waypoint for {:.2f} seconds".format(turn_time))
        lv, rv = self.operate.pibot.set_velocity([0, turn_direction], turning_tick=self.turning_wheel_vel, time=turn_time)
        self.operate.pibot.set_velocity([0, 0], turning_tick=self.turning_wheel_vel, time=0.2)
        turn_meas = measure.Drive(lv, -rv, turn_time)
        self.update_functions(turn_meas)

    def estimate_align_time(self, waypoint, robot_pose):
        try:
            if waypoint.shape[0] == 2 or waypoint.shape[1] == 2:
                return 0, 1
        except:
            pass
        waypoint.reshape(3,1)
        angle_diff = clamp_angle(waypoint[2] - robot_pose[2])
        baseline_val = self.baseline[min(self.baseline.keys(), key=lambda x: abs(float(x) - angle_diff))]
        turn_direction = 1 if angle_diff > 0 else -1
        angular_velocity = max(1e-6, (self.turning_wheel_vel * self.scaleSingle * 2) / baseline_val)
        turn_time = abs(angle_diff) / angular_velocity
        return turn_time.item(), turn_direction
    
    def estimate_move_time(self, waypoint, robot_pose):
        if waypoint.shape[0] < 3 or waypoint[2] is False:
            waypoint[2] = robot_pose[2]
        drive_time = self.estimate_drive_time(waypoint, robot_pose)
        turn_time_to_heading = self.estimate_turn_time(waypoint, robot_pose)
        turn_time_to_waypoint = self.estimate_align_time(waypoint, robot_pose)
        return drive_time + turn_time_to_heading + turn_time_to_waypoint

    def start_display(self):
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
        start = True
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
        self.canvas = canvas
        self.start = start


def close(sig, frame):
    nav.operate.pibot.set_velocity([0, 0])
    sys.exit(0)

if __name__ == "__main__":
    os.environ['SDL_VIDEO_WINDOW_POS'] = f'{800},{50}'
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=str, default='M3_prac_map_full.txt')
    parser.add_argument("--ip", metavar='', type=str, default='192.168.50.1')
    parser.add_argument("--port", metavar='', type=int, default=8080)
    parser.add_argument("--calib_dir", type=str, default="calibration/param/")
    parser.add_argument("--save_data", action='store_true')
    parser.add_argument("--play_data", action='store_true')
    parser.add_argument("--yolo_model", default='YOLO/model/yolov8_model.pt')
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--stage", type=int, default=1)

    parser.add_argument("--astar_scale_factor", type=int, default=100)
    parser.add_argument("--x_distance_from_origin_m", type=float, default=1.2)
    parser.add_argument("--y_distance_from_origin_m", type=float, default=1.2)
    parser.add_argument("--grid_width", type=float, default=2.4)
    parser.add_argument("--grid_height", type=float, default=2.4)
    parser.add_argument("--aruco_buffer_m", type=float, default=0.30)
    parser.add_argument("--fruit_buffer_navigation_m", type=float, default=0.20)
    parser.add_argument("--fruit_buffer_collection_m", type=float, default=0.1)
    parser.add_argument("--polyline_epsilon_ratio", type=float, default=5)
    parser.add_argument("--max_path_length_m", type=float, default=0.1)
    parser.add_argument("--update_robot_pose_while_moving", type=float, nargs=2, default=[1, 1])
    parser.add_argument("--target_cluster_distance_m", type=float, default=0.25)
    parser.add_argument("--boundary_safe_buffer_m", type=float, default=0.15)
    parser.add_argument("--robot_safe_buffer_m", type=float, default=0.13)
    parser.add_argument("--aruco_marker_length_m", type=float, default=0.07)
    parser.add_argument("--aruco_cube_length_m", type=float, default=0.081)
    parser.add_argument("--camera_distance_from_robot_center_m", type=float, default=0.0355)
    parser.add_argument("--max_detection_distance_m", type=float, default=0.5)
    parser.add_argument("--fov_degrees", type=float, default=60)
    parser.add_argument("--aruco_min_dist", type=float, default=0.1)
    parser.add_argument("--aruco_max_dist", type=float, default=0.5)
    parser.add_argument("--target_min_dist", type=float, default=0.1)
    parser.add_argument("--target_max_dist", type=float, default=0.5)
    args, _ = parser.parse_known_args()
    signal.signal(signal.SIGINT, close)
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    nav = Navigate(args)
    nav.start()