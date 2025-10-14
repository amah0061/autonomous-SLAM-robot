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
    def __init__(self, parent,astar_scale_factor, 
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
        self.parent = parent

        super().__init__(*args, **kwargs)
            
    def check_neighbors(self, start, end, graph, open_list,
                        open_value=True, backtrace_by=None, going_to="point"):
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
        min = 0
        if going_to == "point":
            min = 0
            max = 3
        elif going_to == "collection":
            min = 5
            max = 12
        elif going_to == "scan":
            min = 0
            max = 25
            
        if not backtrace_by and distance <= max  and  distance >= min:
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

    def find_path(self, start, end, grid, going_to="scan"):

        start.g = 0
        start.f = 0
        self.clean_grid(grid)

        self.start_time = time.time()  # execution time limitation
        self.runs = 0  # count number of iterations
        start.opened = True

        open_list = SimpleHeap(start, grid)

        if going_to=="collection":
            # calculate the distance between the start and end
            distance = np.sqrt((start.x - end.x)**2 + (start.y - end.y)**2)
            if distance < 19:
                return None

        while len(open_list) > 0:
            self.runs += 1
            self.keep_running()

            path = self.check_neighbors(start, end, grid, open_list, going_to=going_to)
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
