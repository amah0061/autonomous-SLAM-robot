"""
This code has been sourced from Brean- Python Pathfinding on Github
https://github.com/brean/python-pathfinding.git

We used these as a base for our code and did modify them to suit the tasks at hand
"""

from pathfinding.finder.a_star import AStarFinder
import numpy as np
from pathfinding.core.util import backtrace, bi_backtrace
from pathfinding.core.node import GridNode
from pathfinding.core.heap import SimpleHeap
import time


class CustomAStarFinder(AStarFinder):
    def __init__(self, astar_scale_factor, 
        x_distance_from_origin_m, y_distance_from_origin_m,    
        aruco_buffer_m, fruit_buffer_navigation_m, 
        fruit_buffer_collection_m, 
        allow_diagonal_movement, *args, **kwargs):

        self.astar_scale_factor = astar_scale_factor
        self.x_distance_from_origin_m = x_distance_from_origin_m
        self.y_distance_from_origin_m = y_distance_from_origin_m
        self.aruco_buffer_m = aruco_buffer_m
        self.fruit_buffer_navigation_m = fruit_buffer_navigation_m
        self.fruit_buffer_collection_m = fruit_buffer_collection_m
        self.allow_diagonal_movement = allow_diagonal_movement

        self.offset = self.x_distance_from_origin_m * self.astar_scale_factor
        self.max_x = self.x_distance_from_origin_m * self.astar_scale_factor + self.offset
        self.max_y = self.y_distance_from_origin_m * self.astar_scale_factor + self.offset
        self.grid_width = int(self.max_x) + 1
        self.grid_height = int(self.max_y) + 1

        super().__init__(*args, **kwargs)
            
    def check_neighbors(self, start, end, graph, open_list,
                        open_value=True, backtrace_by=None, closer=False):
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
        min = 15
        max = 25
        
        if closer:
            min = 11
            max = 20
            
        if not backtrace_by and distance < max  and  distance > min:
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

    def find_path(self, start, end, grid, closer=False):

        start.g = 0
        start.f = 0
        self.clean_grid(grid)

        self.start_time = time.time()  # execution time limitation
        self.runs = 0  # count number of iterations
        start.opened = True

        open_list = SimpleHeap(start, grid)

        while len(open_list) > 0:
            self.runs += 1
            self.keep_running()

            path = self.check_neighbors(start, end, grid, open_list, closer=closer)
            if path:
                return path, self.runs

    def add_additional_point(self, path, end_node):
        if not path:
            return path

        last_point = [path[-1].x, path[-1].y]
        goal_point = (end_node.x, end_node.y)

        # Calculate the vector from the last point to the goal
        vector_to_goal = (goal_point[0] - last_point[0], goal_point[1] - last_point[1])
        distance_to_goal = (vector_to_goal[0]**2 + vector_to_goal[1]**2)**0.5
        # Calculate the new point 0.5 units closer to the goal
        if distance_to_goal > 0:
            scale = 0.5 / distance_to_goal
            new_point = GridNode()
            new_point.x = last_point[0] + vector_to_goal[0] * scale
            new_point.y = last_point[1] + vector_to_goal[1] * scale
        return path


    def update_aruco_matrix(aruco_true_pos):
        self.aruco_matrix = [[1 for _ in range(self.grid_width)] for _ in range(self.grid_height)]
        for aruco in self.aruco_true_pos:
            x, y = int(aruco[0] * self.astar_scale_factor + self.offset), int(aruco[1] * self.astar_scale_factor + self.offset)
            
            # Define the radius of the hexagon
            hex_radius = self.aruco_buffer_m

            for dy in range(-hex_radius, hex_radius + 1):
                # The width of the row changes based on the distance from the center
                # This creates the hexagonal shape on a grid
                if abs(dy) < hex_radius / 2:
                    # Wider part of the hexagon
                    width = hex_radius
                else:
                    # Tapered parts of the hexagon
                    width = hex_radius - (abs(dy) - hex_radius // 2) * 2

                for dx in range(-width, width + 1):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        self.aruco_matrix[y + dy][x + dx] = 0  # Mark as obstacle

    def update_targets_matrix(targets_true_pos):
        matrixNew = self.aruco_matrix.copy()
        for fruit in targets_true_pos:
            x, y = int(fruit[0] * self.astar_scale_factor + self.offset), int(fruit[1] * self.astar_scale_factor + self.offset)
            
            # Define the radius of the hexagon
            hex_radius = self.fruit_buffer_navigation_m

            for dy in range(-hex_radius, hex_radius + 1):
                # Calculate the effective width for the current row (dy) to create a hexagon shape
                width = hex_radius - abs(dy)
                
                for dx in range(-width, width + 1):
                    if 0 <= x + dx < grid_width and 0 <= y + dy < grid_height:
                        matrixNew[y + dy][x + dx] = 0  # Mark as obstacle
        self.targets_matrix = matrixNew

    def update_collection_matrix(targets_true_pos):
        matrixNew = self.aruco_matrix.copy()
        buffer_radius2 = int( 0.2 *self.astar_scale_factor)
        for fruit in fruits_true_pos:
            x, y = int(fruit[0] * self.astar_scale_factor + self.offset), int(fruit[1] * self.astar_scale_factor + self.offset)

            hex_radius = buffer_radius2

            for dy in range(-hex_radius, hex_radius + 1):
                # The width of the row changes based on the distance from the center
                width = hex_radius - abs(dy)
                
                for dx in range(-width, width + 1):
                    if 0 <= x + dx < grid_width and 0 <= y + dy < grid_height:
                        matrixNew[y + dy][x + dx] = 0  # Mark as obstacle
        
        self.collection_matrix = matrixNew



