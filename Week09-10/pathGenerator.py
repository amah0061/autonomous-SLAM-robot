
import multiprocessing
import itertools
import numpy as np
import math
import logging
from vector_helpers import get_distance_robot_to_goal
from customAStarFinder import CustomAStarFinder
from pathfinding.core.grid import Grid
import cv2
import os
from vector_helpers import clamp_angle
import copy

class pathGenerator:
    def __init__(self, parent, grid_width, grid_height, 
    x_distance_from_origin_m, 
    y_distance_from_origin_m, 
    poly_epsilon_ratio,
     max_path_length_m, astar_scale_factor, aruco_buffer_m, 
     fruit_buffer_navigation_m, fruit_buffer_collection_m, 
     allow_diagonal_movement,
     max_detection_distance_m,
     fov_degrees, aruco_min_dist, 
     aruco_max_dist, 
     target_min_dist, 
     target_max_dist):
        self.poly_epsilon_ratio = poly_epsilon_ratio
        self.max_path_length_m = max_path_length_m
        self.collection_radius = parent.fruit_buffer_collection_m * parent.astar_scale_factor
        self.astar_scale_factor = astar_scale_factor
        self.aruco_buffer_m = int(aruco_buffer_m * astar_scale_factor)
        self.fruit_buffer_navigation_m = int(fruit_buffer_navigation_m * astar_scale_factor)
        self.fruit_buffer_collection_m = int(fruit_buffer_collection_m * astar_scale_factor)
        self.x_offset = x_distance_from_origin_m * astar_scale_factor
        self.y_offset = y_distance_from_origin_m * astar_scale_factor
        self.allow_diagonal_movement = allow_diagonal_movement
        self.parent = parent
        self.matrices = {}
        self.max_x = grid_width * astar_scale_factor + self.x_offset
        self.max_y = grid_height * astar_scale_factor + self.y_offset
        self.grid_width = int(self.max_x) + 1
        self.grid_height = int(self.max_y) + 1
        self.finder = CustomAStarFinder(parent, self.astar_scale_factor, x_distance_from_origin_m, y_distance_from_origin_m, self.aruco_buffer_m, self.fruit_buffer_navigation_m, self.fruit_buffer_collection_m, self.allow_diagonal_movement)
        self.update_boundary_matrix()
        self.update_aruco_matrix()
        self.update_obstacle_matrix()
        self.update_collection_matrix()
        self.dump_all_matrices()

    def update_boundary_matrix(self):
        # make it self.parent.boundary_safe_buffer_m in from the boundary
        self.boundary_matrix = [[1 for _ in range(self.grid_width)] for _ in range(self.grid_height)]
        buffer = self.parent.boundary_safe_buffer_m * self.astar_scale_factor
        for i in range(self.grid_width):
            for j in range(self.grid_height):
                if i < buffer or i > self.grid_width - buffer or j < buffer or j > self.grid_height - buffer:
                    self.boundary_matrix[i][j] = 0


    def find_shortest_path_brute_force(self, start, search_targets, target_waypoints):
        if search_targets is None:
            return None, None, None
        target_names = search_targets
        target_names_permutations = set(itertools.permutations(target_names))
        possible_paths = {}
        for target_perm in target_names_permutations:
            possible_paths[target_perm]  = [[target_waypoints[target+"_0"]["x"], target_waypoints[target+"_0"]["y"], None] for target in target_perm]
        
        min_time = float('inf')
        best_path_coords = None
        best_path_names = None

        for target_names, target_coords in possible_paths.items():
            current_time = 0.0
            current_path_coords = [start]+target_coords

            # Calculate time for the first leg: start to the first fruit
            waypoints = self.generate_path(start, current_path_coords[1])
            for i in range(1, waypoints.shape[0]):
                current_time += self.parent.estimate_drive_time(waypoints[i], waypoints[i-1])
                #current_time += estimate_move_time(waypoints[i], waypoints[i-1])
            # Calculate time for the intermediate legs: from fruit to fruit
            for j in range(1, len(current_path_coords)-1):
                point_a = current_path_coords[j]
                point_b = current_path_coords[j+1]
                waypoints = self.generate_path(point_a, point_b, matrix)
                for i in range(1, waypoints.shape[0]):
                    current_time += self.estimate_move_time(waypoints[i], waypoints[i-1])
            # Check if this path is the new best path.
            if current_time < min_time:
                min_time = current_time
                best_path_coords = current_path_coords[1:]
                best_path_names = target_names

        return min_time, best_path_coords, best_path_names
    
    def prepare_to_move_backwards(self, start):
        remove_obstacles = []
        start_cm = (int(np.round(start[0] * self.astar_scale_factor + self.x_offset)), int(np.round(start[1] * self.astar_scale_factor + self.y_offset)))
        for object in self.matrices:
            # create grid for that matrix
            grid = Grid(matrix=self.matrices[object])
            start_node = grid.node(*start_cm)
            if not start_node.walkable:
                remove_obstacles.append(object)
        for object in remove_obstacles:
            self.matrices.pop(object)
        self.create_reverse_matrix()

    def find_nearest_walkable_cell(self, grid, target_cm, max_search_radius=100):
        tx, ty = target_cm
        
        for radius in range(max_search_radius + 1):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx == 0 and dy == 0 and radius == 0:
                        continue
                    test_x, test_y = tx + dx, ty + dy
                    if (0 <= test_x < self.grid_width and 
                        0 <= test_y < self.grid_height):
                        test_node = grid.node(test_x, test_y)
                        if test_node.walkable:
                            return (test_x, test_y)
        return None

    def generate_path(self, start, goal, reverse=False, going_to="scan"):
        # Convert positions from meters to centimeters
        # Define the offset to handle negative coordinates
        # returns none if end or start is outside of map or if start is in obstacle
        distanceBetweenPoints = get_distance_robot_to_goal(np.array(start), np.array(goal))
        print("dist", distanceBetweenPoints)
        if distanceBetweenPoints.item() < 0.02:
            print("start is too close to goal")
            return np.array([])
        if reverse:
            matrix = self.reverse_matrix
        else:
            matrix = self.obstacle_matrix
        grid = Grid(matrix=matrix)
        self.grid = grid
        start_cm = (int(np.round(start[0] * self.astar_scale_factor + self.x_offset)), int(np.round(start[1] * self.astar_scale_factor + self.y_offset)))
        goal_cm = (int(np.round(goal[0] * self.astar_scale_factor + self.x_offset)), int(np.round(goal[1] * self.astar_scale_factor + self.y_offset)))
        goal_node = grid.node(*goal_cm)
        start_not_walkable = False
        try:
            start_node = grid.node(*start_cm)
            orginal_start_node = start_node
            if not start_node.walkable:
                # Try to find nearest walkable cell
                start_not_walkable = True
                nearest_walkable = self.find_nearest_walkable_cell(grid, start_cm)
                if nearest_walkable:
                    start_cm = nearest_walkable
                    start_node = grid.node(*start_cm)
                else:
                    return "start is in obstacle"
        except:
            return None

        if not goal_node.walkable and going_to=="point":
            goal_node = self.find_nearest_walkable_cell(grid, goal_cm)
            if goal_node:
                goal_node = grid.node(*goal_node)
            else:
                return "goal is in obstacle"
        if going_to=="point":
            path = self.finder.find_path(start_node, goal_node, grid, going_to="point")
        else:
            path = self.finder.find_path(start_node, goal_node, grid, going_to="scan")
        
        if path is not None:
            path, _ = path
            lastNodeFromPath = path[-1]
            path = np.array([[x, y] for x, y in path])

            # Convert back to meters
            p = cv2.arcLength(path, True)
            epsilon = self.poly_epsilon_ratio
            pathBefore = path
            path = cv2.approxPolyDP(path, epsilon, False)
            path = path.squeeze(1)
        else:
            lastNodeFromPath = orginal_start_node
            path = np.array([])

        gridCollection = Grid(matrix=self.collection_matrix)
        start_node_collection = lastNodeFromPath
        goal_node_collection = gridCollection.node(*goal_cm)
        exit_point = self.find_nearest_walkable_cell(grid, lastNodeFromPath)
        exit_point = (np.array([exit_point[0], exit_point[1]]) - self.x_offset) / self.astar_scale_factor
        self.parent.exit_point = exit_point
        if going_to=="collection" and (start_not_walkable or len(path) < 2):
            pathCollection = self.finder.find_path(start_node_collection, goal_node_collection, gridCollection, going_to="collection")
        else:
            pathCollection = None
        if pathCollection is not None:
            pathCollection, _ = pathCollection
            pathCollection = np.array([(x, y) for x, y in pathCollection])
            p = cv2.arcLength(pathCollection, True)
            epsilon = self.poly_epsilon_ratio
            pathCollection = cv2.approxPolyDP(pathCollection, epsilon, False)
            pathCollection = pathCollection.squeeze(1)
            pathCollection = pathCollection[1:]
            path = np.concatenate((path, pathCollection), axis=0)
        path = (path - self.x_offset) / self.astar_scale_factor


        if len(path) < 2:
            return path.reshape(-1, 2)[1:]

        new_path = [path[0]]  # Start with first point

        for i in range(1, len(path)):
            current_point = path[i-1]
            next_point = path[i]
            
            # Calculate distance between consecutive points
            distance = np.linalg.norm(next_point - current_point)
            
            if distance <= self.max_path_length_m:
                # Segment is short enough, add the next point
                new_path.append(next_point)
            else:
                # Segment is too long, insert intermediate points
                num_segments = int(np.ceil(distance / self.max_path_length_m))
                
                for j in range(1, num_segments + 1):
                    # Linear interpolation between current and next point
                    t = j / num_segments
                    intermediate_point = current_point + t * (next_point - current_point)
                    new_path.append(intermediate_point)
        path = np.array(new_path).reshape(-1, 2)
        return path[1:]
    
    def hexagon_points(self, center, radius):
        cx, cy = center
        points = []
        for i in range(6):
            angle = i * np.pi / 3
            x = int(cx + radius * np.cos(angle))
            y = int(cy + radius * np.sin(angle))
            points.append([x, y])
        return np.array(points, dtype=np.int32)

    def is_point_in_hexagon(self, point, center, radius):
        px, py = point
        cx, cy = center
        dx = px - cx
        dy = py - cy
        distance = np.sqrt(dx*dx + dy*dy)
        if distance > radius:
            return False
        angle = np.arctan2(dy, dx)
        if angle < 0:
            angle += 2 * np.pi
        sector = int(angle / (np.pi / 3))
        if sector >= 6:
            sector = 0
        hex_radius = radius * np.cos(np.pi / 6)
        return distance <= hex_radius

    def update_aruco_matrix(self):
        self.aruco_matrix = copy.deepcopy(self.boundary_matrix)
        for aruco, tag in zip(self.parent.operate.ekf.markers.T, self.parent.operate.ekf.taglist):
            self.matrices[tag] = [[1 for _ in range(self.grid_width)] for _ in range(self.grid_height)]
            x, y = int(aruco[0] * self.astar_scale_factor + self.x_offset), int(aruco[1] * self.astar_scale_factor + self.y_offset)
            
            hex_radius = int(self.parent.aruco_buffer_m * self.astar_scale_factor)

            for dy in range(-hex_radius, hex_radius + 1):
                for dx in range(-hex_radius, hex_radius + 1):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        if self.is_point_in_hexagon((x + dx, y + dy), (x, y), hex_radius):
                            self.aruco_matrix[y + dy][x + dx] = 0
                            self.matrices[tag][y + dy][x + dx] = 0

    def update_obstacle_matrix(self):
        targets_true_pos = self.parent.operate.target_est.items()
        matrixNew = copy.deepcopy(self.aruco_matrix)
        hex_radius = int(self.parent.fruit_buffer_navigation_m * self.astar_scale_factor)

        for name, fruit in targets_true_pos:
            self.matrices[name] = [[1 for _ in range(self.grid_width)] for _ in range(self.grid_height)]
            x, y = int(fruit["x"] * self.astar_scale_factor + self.x_offset), int(fruit["y"] * self.astar_scale_factor + self.y_offset)
            
            for dy in range(-hex_radius, hex_radius + 1):
                for dx in range(-hex_radius, hex_radius + 1):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        if self.is_point_in_hexagon((x + dx, y + dy), (x, y), hex_radius):
                            matrixNew[y + dy][x + dx] = 0
                            self.matrices[name][y + dy][x + dx] = 0
        self.obstacle_matrix = matrixNew

    def update_collection_matrix(self):
        matrixNew = copy.deepcopy(self.aruco_matrix)
        hex_radius = int(self.parent.fruit_buffer_collection_m * self.astar_scale_factor)
        for fruit in self.parent.operate.target_est.values():
            x, y = int(fruit["x"] * self.astar_scale_factor + self.x_offset), int(fruit["y"] * self.astar_scale_factor + self.y_offset)
            for dy in range(-hex_radius, hex_radius + 1):
                for dx in range(-hex_radius, hex_radius + 1):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        if self.is_point_in_hexagon((x + dx, y + dy), (x, y), hex_radius):
                            matrixNew[y + dy][x + dx] = 0
        self.collection_matrix = matrixNew

    def create_reverse_matrix(self):
        # multiply all matrices from self.matrices
        reverse_matrix = [[1 for _ in range(self.grid_width)] for _ in range(self.grid_height)]
        for name, matrix in self.matrices.items():
            reverse_matrix = np.multiply(reverse_matrix, matrix)
        
        self.reverse_matrix = reverse_matrix
        self.obstacle_matrix = reverse_matrix
    
    def save_binary_matrix_image(self, matrix, out_path):
        # Saves a 0/1 matrix as a PNG: 1=white (255), 0=black (0).
        arr = np.array(matrix, dtype=np.uint8) * 255
        cv2.imwrite(out_path, arr)
    
    def find_waypoints_for_target_aruco_visibility(self, target_est, aruco_markers, taglist, target_list=None,
    fov_degrees=40, aruco_min_dist=0.25, aruco_max_dist=2.4, 
    target_min_dist=0.3, target_max_dist=0.5):

        waypoints = []
        target_keys = []
        aruco_markers_list = []
        fov_rad = np.deg2rad(fov_degrees)
        
        # Get target positions from target_est
        target_positions = []
        if target_list is None:
            # Use all targets if no specific list provided
            for target_name, target_data in target_est.items():
                target_positions.append({
                    'name': target_name,
                    'x': target_data['x'],
                    'y': target_data['y']
                })
        else:
            # Use only specified targets
            for target_name in target_list:
                if target_name in target_est:
                    target_data = target_est[target_name]
                    target_positions.append({
                        'name': target_name,
                        'x': target_data['x'],
                        'y': target_data['y']
                    })
        
        if not target_positions or aruco_markers.shape[1] == 0:
            return [], [], []
        
        # Convert ARUCO markers to list of positions with tag numbers
        aruco_positions = []
        for i in range(aruco_markers.shape[1]):
            aruco_positions.append({
                'x': aruco_markers[0, i],
                'y': aruco_markers[1, i],
                'tag': taglist[i] if i < len(taglist) else i
            })
        
        # Generate candidate waypoints around each target
        for target in target_positions:
            target_x, target_y = target['x'], target['y']
            target_name = target['name']
            
            # Generate candidate positions around the target
            for angle_offset in np.linspace(0, 2*np.pi, 16):  # directions around target
                for distance in np.linspace(target_min_dist, target_max_dist, 6):  # distances
                    # Calculate candidate robot position
                    robot_x = target_x - distance * np.cos(angle_offset)
                    robot_y = target_y - distance * np.sin(angle_offset)
                    robot_theta = clamp_angle(angle_offset)
                    
                    # Set current candidate point for visualization
                    candidate_point = [robot_x, robot_y, robot_theta]
                    visible_aruco = self._is_valid_waypoint_with_aruco(robot_x, robot_y, robot_theta, target, aruco_positions, 
                                            fov_rad, aruco_min_dist, aruco_max_dist, target_min_dist, target_max_dist)
                    if visible_aruco is not None:
                        waypoints.append([robot_x, robot_y, robot_theta])
                        target_keys.append(target_name)
                        aruco_markers_list.append(visible_aruco)
        
        # Also generate candidate waypoints around each ARUCO marker
        for aruco in aruco_positions:
            aruco_x, aruco_y = aruco['x'], aruco['y']
            aruco_tag = aruco['tag']
            
            # For each ARUCO, check visibility with each target
            for target in target_positions:
                # Generate candidate positions around the ARUCO marker
                for angle_offset in np.linspace(0, 2*np.pi, 16):  # 16 directions around ARUCO
                    for distance in np.linspace(aruco_min_dist, aruco_max_dist, 5):  # 5 distances
                        # Calculate candidate robot position
                        robot_x = aruco_x - distance * np.cos(angle_offset)
                        robot_y = aruco_y - distance * np.sin(angle_offset)
                        robot_theta = clamp_angle(angle_offset)
                        
                        # Set current candidate point for visualization
                        candidate_point = [robot_x, robot_y, robot_theta]
                        if hasattr(self.parent, 'operate') and hasattr(self.parent.operate, 'parent'):
                            self.parent.operate.parent.current_candidate_point = candidate_point
                        
                        # Check if this position meets all requirements for the specific target
                        visible_target = self._is_valid_waypoint_with_target(robot_x, robot_y, robot_theta, target, [aruco], 
                                                fov_rad, aruco_min_dist, aruco_max_dist, target_min_dist, target_max_dist)
                        if visible_target is not None:
                            waypoints.append([robot_x, robot_y, robot_theta])
                            target_keys.append(visible_target)
                            aruco_markers_list.append(aruco_tag)
        
        # Group waypoints by target and find closest one for each target
        target_waypoints = {}
        robot_state = self.parent.operate.ekf.robot.state
        
        for i, waypoint in enumerate(waypoints):
            target_name = target_keys[i]
            aruco_tag = aruco_markers_list[i]
            
            # Calculate distance from robot state to this waypoint
            dist_from_robot = np.sqrt((waypoint[0] - robot_state[0, 0])**2 + (waypoint[1] - robot_state[1, 0])**2)
            
            # If this is the first waypoint for this target, or if it's closer to robot
            if (target_name not in target_waypoints or 
                dist_from_robot < target_waypoints[target_name]['dist_from_robot']):
                target_waypoints[target_name] = {
                    'waypoint': waypoint,
                    'dist_from_robot': dist_from_robot,
                    'aruco_tag': aruco_tag
                }
        
        # Clear candidate point when function finishes
        if hasattr(self.parent, 'operate') and hasattr(self.parent.operate, 'parent'):
            self.parent.operate.parent.current_candidate_point = None
        
        # Return only the closest waypoint for each target with their keys and ARUCO markers
        closest_waypoints = []
        final_target_keys = []
        final_aruco_markers = []
        for target_name, data in target_waypoints.items():
            closest_waypoints.append(data['waypoint'])
            final_target_keys.append(target_name)
            final_aruco_markers.append(data['aruco_tag'])
        
        return closest_waypoints, final_target_keys, final_aruco_markers
    
    def _is_valid_waypoint_with_aruco(self, robot_x, robot_y, robot_theta, target, arucos, fov_rad, 
                                     aruco_min_dist, aruco_max_dist, target_min_dist, target_max_dist):

        # Check if robot position is within map bounds
        grid = self.grid
        robot_cm = (int(np.round(robot_x* self.astar_scale_factor + self.x_offset)), int(np.round(robot_y* self.astar_scale_factor + self.y_offset)))
        try:
            robot_node = grid.node(*robot_cm)
        except:
            return None
        if not robot_node.walkable:
            return None
        
        # Check target visibility and distance requirements for the specific target
        target_x, target_y = target['x'], target['y']
        dist_to_target = np.sqrt((robot_x - target_x)**2 + (robot_y - target_y)**2)
        
        if not (target_min_dist <= dist_to_target <= target_max_dist):
            return None
            
        # Check if target is within FOV
        robot_theta = robot_theta + np.pi % (2*np.pi)
        angle_to_target = np.arctan2(target_y - robot_y, target_x - robot_x)
        angle_diff = abs(angle_to_target - robot_theta)
        angle_diff = min(angle_diff, 2*np.pi - angle_diff)  # Handle wrap-around
        
        if angle_diff > fov_rad / 2:
            return None
        
        # Check ARUCO visibility and distance requirements
        visible_arucos = []
        for aruco in arucos:
            aruco_x, aruco_y = aruco['x'], aruco['y']
            dist_to_aruco = np.sqrt((robot_x - aruco_x)**2 + (robot_y - aruco_y)**2)
            
            if aruco_min_dist <= dist_to_aruco <= aruco_max_dist:
                # Check if ARUCO is within FOV
                angle_to_aruco = np.arctan2(aruco_y - robot_y, aruco_x - robot_x)
                angle_diff = abs(angle_to_aruco - robot_theta)
                angle_diff = min(angle_diff, 2*np.pi - angle_diff)  # Handle wrap-around
                
                if angle_diff <= fov_rad / 2:
                    visible_arucos.append(aruco)
        
        if not visible_arucos:
            return None
        
        # Return the first visible ARUCO tag
        return visible_arucos[0]['tag']
    
    def _is_valid_waypoint_with_target(self, robot_x, robot_y, robot_theta, target, arucos, fov_rad, 
                                      aruco_min_dist, aruco_max_dist, target_min_dist, target_max_dist):

        # Check if robot position is within map bounds
        grid = self.grid
        robot_cm = (int(np.round(robot_x* self.astar_scale_factor + self.x_offset)), int(np.round(robot_y* self.astar_scale_factor + self.y_offset)))
        try:
            robot_node = grid.node(*robot_cm)
        except:
            return None
        if not robot_node.walkable:
            return None
        
        # Check target visibility and distance requirements for the specific target
        target_x, target_y = target['x'], target['y']
        dist_to_target = np.sqrt((robot_x - target_x)**2 + (robot_y - target_y)**2)
        
        if not (target_min_dist <= dist_to_target <= target_max_dist):
            return None
            
        # Check if target is within FOV
        angle_to_target = np.arctan2(target_y - robot_y, target_x - robot_x)
        angle_diff = abs(angle_to_target - robot_theta)
        angle_diff = min(angle_diff, 2*np.pi - angle_diff)  # Handle wrap-around
        
        if angle_diff > fov_rad / 2:
            return None
        
        # Check ARUCO visibility and distance requirements
        visible_arucos = []
        for aruco in arucos:
            aruco_x, aruco_y = aruco['x'], aruco['y']
            dist_to_aruco = np.sqrt((robot_x - aruco_x)**2 + (robot_y - aruco_y)**2)
            
            if aruco_min_dist <= dist_to_aruco <= aruco_max_dist:
                # Check if ARUCO is within FOV
                angle_to_aruco = np.arctan2(aruco_y - robot_y, aruco_x - robot_x)
                angle_diff = abs(angle_to_aruco - robot_theta)
                angle_diff = min(angle_diff, 2*np.pi - angle_diff)  # Handle wrap-around
                
                if angle_diff <= fov_rad / 2:
                    visible_arucos.append(aruco)
        
        if not visible_arucos:
            return None
        
        # Return the specific target name
        return target['name']

    def dump_all_matrices(self,out_dir="matrix_debug"):

        os.makedirs(out_dir, exist_ok=True)

        self.save_binary_matrix_image(self.aruco_matrix, os.path.join(out_dir, "aruco_matrix.png"))
        self.save_binary_matrix_image(self.obstacle_matrix, os.path.join(out_dir, f"obstacle_matrix_{self.parent.aruco_buffer_m}.png"))
        self.save_binary_matrix_image(self.collection_matrix, os.path.join(out_dir, "collection_matrix.png"))

        # Per-object masks (each is 0/1)
        for name, mat in self.matrices.items():
            safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name))
            self.save_binary_matrix_image(mat, os.path.join(out_dir, f"mask_{safe}.png"))

    #Saves:
      #- aruco_matrix.png
      #- obstacle_matrix.png
      #- collection_matrix.png
      #- one PNG per entry in pg.matrices (e.g., each ArUco tag / fruit name)
      #- a composite overlay (color-coded) for quick visual inspection
