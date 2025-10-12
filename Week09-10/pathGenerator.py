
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

class pathGenerator:
    def __init__(self, parent, grid_width, grid_height, x_distance_from_origin_m, y_distance_from_origin_m, poly_epsilon_ratio, max_path_length_m, astar_scale_factor, aruco_buffer_m, fruit_buffer_navigation_m, fruit_buffer_collection_m, allow_diagonal_movement):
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
        self.update_aruco_matrix()
        self.update_obstacle_matrix()
        self.update_collection_matrix()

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
                current_time += estimate_move_time(waypoints[i], waypoints[i-1])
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

        # #print(f"Generated {len(tasks_to_process)} possible paths to check.")
        
        min_time = float('inf')
        best_path_coords = None
        best_path_names = None
        
        # Use a Pool to manage worker processes
        num_cores = multiprocessing.cpu_count()
        # #print(f"Using {num_cores} CPU cores for parallel processing.")
        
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

    def move_from_nearest_cube(self, robot_pose):
        '''
        When inside a cube buffer, compute a point in the opposite direction
        of the nearest aruco cube and generate a path out of the buffer area
        '''

        rx, ry, _ = robot_pose

        nearest_cube = None
        nearest_dist = float('inf')
        for aruco, tag in zip(self.parent.operate.ekf.markers.T, self.parent.operate.ekf.taglist):
            cx, cy = aruco[0], aruco[1]
            dist = np.sqrt((rx - cx)**2 + (ry - cy)**2)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_cube = (cx, cy)

        if nearest_cube is None:
            print("No aruco found")
            return None
        
        move_vec = np.array([rx - nearest_cube[0], ry - nearest_cube[1]])
        if np.linalg.norm(move_vec) == 0:
            print("Robot thinks we are on top of cube")
            move_vec = np.array([0.05, 0])

        move_vec = move_vec / np.linalg.norm(move_vec)

        move_dist = 0.02
        escape_point = np.array([rx, ry]) + (move_vec * move_dist)
        #escape_point = self.parent.last_path[0]
        return np.array([escape_point])

    def find_nearest_walkable_cell(self, grid, target_cm, max_search_radius=10):
        """Find the nearest walkable cell to the target position"""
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

    def generate_path(self, start, goal, reverse=False, exact=False, going_to_collection=False):
        # Convert positions from meters to centimeters
        # Define the offset to handle negative coordinates
        # returns none if end or start is outside of map or if start is in obstacle
        distanceBetweenPoints = get_distance_robot_to_goal(np.array(start), np.array(goal))
        print("dist", distanceBetweenPoints)
        if distanceBetweenPoints.item() < 0.05:
            print("start is too close to goal")
            return np.array([])
        if reverse:
            matrix = self.reverse_matrix
        else:
            matrix = self.obstacle_matrix
        grid = Grid(matrix=matrix)
        start_cm = (int(np.round(start[0] * self.astar_scale_factor + self.x_offset)), int(np.round(start[1] * self.astar_scale_factor + self.y_offset)))
        goal_cm = (int(np.round(goal[0] * self.astar_scale_factor + self.x_offset)), int(np.round(goal[1] * self.astar_scale_factor + self.y_offset)))
        goal_node = grid.node(*goal_cm)
        try:
            start_node = grid.node(*start_cm)
            if not start_node.walkable:
                # Try to find nearest walkable cell
                nearest_walkable = self.find_nearest_walkable_cell(grid, start_cm)
                if nearest_walkable:
                    start_cm = nearest_walkable
                    start_node = grid.node(*start_cm)
                else:
                    return "start is in obstacle"
        except:
            return None

        # Create an A* finder instance
        
        # Find the path
        
        path = self.finder.find_path(start_node, goal_node, grid, exact=False)
        
        if path is not None:
            path, _ = path
            lastNodeFromPath = path[-1]
            path = np.array([[x, y] for x, y in path])

            # Convert back to meters
            ##print("path before opt", path)
            p = cv2.arcLength(path, True)
            epsilon = self.poly_epsilon_ratio
            pathBefore = path
            path = cv2.approxPolyDP(path, epsilon, False)
            path = path.squeeze(1)
        else:
            path = np.array([])

        gridCollection = Grid(matrix=self.collection_matrix)
        start_node_collection = lastNodeFromPath
        goal_node_collection = gridCollection.node(*goal_cm)
        if going_to_collection:
            pathCollection = self.finder.find_path(start_node_collection, goal_node_collection, gridCollection)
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
    
    def update_aruco_matrix(self):
        self.aruco_matrix = [[1 for _ in range(self.grid_width)] for _ in range(self.grid_height)]
        
        for aruco, tag in zip(self.parent.operate.ekf.markers.T, self.parent.operate.ekf.taglist):
            self.matrices[tag] = [[1 for _ in range(self.grid_width)] for _ in range(self.grid_height)]
            x, y = int(aruco[0] * self.astar_scale_factor + self.x_offset), int(aruco[1] * self.astar_scale_factor + self.y_offset)
            
            # Define the radius of the square (half-width/height)
            square_radius = int(self.parent.aruco_buffer_m * self.astar_scale_factor)

            # Create square buffer by iterating through a square region
            for dy in range(-square_radius, square_radius + 1):
                for dx in range(-square_radius, square_radius + 1):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        self.aruco_matrix[y + dy][x + dx] = 0  # Mark as obstacle
                        self.matrices[tag][y + dy][x + dx] = 0

    def update_obstacle_matrix(self):
        targets_true_pos = self.parent.operate.target_est.items()
        matrixNew = self.aruco_matrix.copy()
        square_radius = int(self.parent.fruit_buffer_navigation_m * self.astar_scale_factor)

        for name, fruit in targets_true_pos:
            self.matrices[name] = [[1 for _ in range(self.grid_width)] for _ in range(self.grid_height)]
            x, y = int(fruit["x"] * self.astar_scale_factor + self.x_offset), int(fruit["y"] * self.astar_scale_factor + self.y_offset)
            
            # Create square buffer by iterating through a square region
            for dy in range(-square_radius, square_radius + 1):
                for dx in range(-square_radius, square_radius + 1):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        matrixNew[y + dy][x + dx] = 0  # Mark as obstacle
                        self.matrices[name][y + dy][x + dx] = 0
        self.obstacle_matrix = matrixNew

    def update_collection_matrix(self):
        matrixNew = self.aruco_matrix.copy()
        square_radius = int(self.parent.fruit_buffer_collection_m * self.astar_scale_factor)
        for fruit in self.parent.operate.target_est.values():
            x, y = int(fruit["x"] * self.astar_scale_factor + self.x_offset), int(fruit["y"] * self.astar_scale_factor + self.y_offset)
            # Create square buffer by iterating through a square region
            for dy in range(-square_radius, square_radius + 1):
                for dx in range(-square_radius, square_radius + 1):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        matrixNew[y + dy][x + dx] = 0  # Mark as obstacle
        self.collection_matrix = matrixNew

    def create_reverse_matrix(self):
        # multiply all matrices from self.matrices
        reverse_matrix = [[1 for _ in range(self.grid_width)] for _ in range(self.grid_height)]
        for name, matrix in self.matrices.items():
            reverse_matrix = np.multiply(reverse_matrix, matrix)
        
        self.reverse_matrix = reverse_matrix
        self.obstacle_matrix = reverse_matrix
    
    def save_binary_matrix_image(self, matrix, out_path):
        #Saves a 0/1 matrix as a PNG: 1=white (255), 0=black (0).
        arr = np.array(matrix, dtype=np.uint8) * 255
        # OpenCV expects (H, W); your matrices are [rows][cols] i.e. (height, width) already
        cv2.imwrite(out_path, arr)
    

    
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

