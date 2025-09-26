
import multiprocessing
import itertools
import numpy as np
import math



class pathGenerator:
    def __init__(self, fruits_list, fruits_true_pos,aruco_true_pos, matrix, poly_epsilon_ratio, max_path_length_m):
        self.poly_epsilon_ratio = poly_epsilon_ratio
        self.max_path_length_m = max_path_length_m

    def find_shortest_path_brute_force(self, start,target_waypoints,matrix):
        target_names = target_waypoints.keys()
        target_names_permutations = set(itertools.permutations(target_names))
        possible_paths = {}
        for target_perm in target_names_permutations:
            possible_target_coords[target_perm]  = [target_waypoints[target] for target in target_perm]
        
        min_time = float('inf')
        best_path_coords = None
        best_path_names = None

        for target_names, target_coords in possible_target_coords.items():
            current_time = 0.0
            current_path_coords = [start].extend(target_coords)

            # Calculate time for the first leg: start to the first fruit
            waypoints = self.generate_path(start, current_path_coords[1], matrix)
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

    
    def generate_path(start, goal, obstacle_matrix, collection_matrix):
        # Convert positions from meters to centimeters
        # Define the offset to handle negative coordinates
        offset = 1.2 * scale_factor  # Convert -1.2 to 0
        start_cm = (int(round(start[0] * scale_factor + offset)), int(round(start[1] * scale_factor + offset)))
        goal_cm = (int(round(goal[0] * scale_factor + offset)), int(round(goal[1] * scale_factor + offset)))
        grid = Grid(matrix=obstacle_matrix)
        start_node = grid.node(*start_cm)
        goal_node = grid.node(*goal_cm)

        # Create an A* finder instance
        finder = CustomAStarFinder(diagonal_movement=DiagonalMovement.never)
        # Find the path
        path, _ = finder.find_path(start_node, goal_node, grid)
        path = (path - offset) / scale_factor
        # Convert back to meters
        ##print("path before opt", path)
        p = cv2.arcLength(path, True)
        epsilon = self.polyline_epsilon_ratio*p
        path = cv2.approxPolyDP(path, epsilon, False)

        gridCollection = Grid(matrix=collection_matrix)
        start_node_collection = grid2.node(*start_cm)
        goal_node_collection = grid2.node(*goal_cm)
        pathCollection, _ = finder.find_path(start_node_collection, goal_node_collection, gridCollection)
        pathCollection = (pathCollection - offset) / scale_factor
        p = cv2.arcLength(pathCollection, True)
        epsilon = self.polyline_epsilon_ratio*p
        pathCollection = cv2.approxPolyDP(pathCollection, epsilon, False)
        
        path = np.concatenate((path, pathCollection), axis=0)

        diffs = np.diff(path, axis=0)
        segment_lengths_sq = np.sum(diffs**2, axis=1)
        segment_lengths = np.sqrt(segment_lengths_sq)
        too_long_index = np.argmax(segment_lengths > self.max_path_length_m)

        if too_long_index > 0 or segment_lengths[0] > self.max_path_length_m:
            path = path[:too_long_index + 1]


        return path[1:]