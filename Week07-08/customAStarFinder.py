from pathfinding.finder.a_star import AStarFinder
import numpy as np
from pathfinding.core.util import backtrace, bi_backtrace
from pathfinding.core.node import GridNode

scale_factor = 100
buffer_radius = 0.2
buffer_radius = int(buffer_radius * scale_factor) 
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
        # Calculate the new point 0.5 units closer to the goal
        if distance_to_goal > 0:
            scale = 0.5 / distance_to_goal
            new_point = GridNode()
            new_point.x = last_point[0] + vector_to_goal[0] * scale
            new_point.y = last_point[1] + vector_to_goal[1] * scale
        return path
"""
def create_matrix(fruits_true_pos, aruco_true_pos):
    # Define the offset to handle negative coordinates
    offset = 1.2 * scale_factor  # Convert -1.2 to 0
    # Scale and offset the start and goal positions

    # Determine the grid size based on the maximum extent of the positions
    max_x = 1.2 * scale_factor + offset
    max_y = 1.2 * scale_factor + offset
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

    """

def create_matrix(fruits_true_pos, aruco_true_pos):
    # Define the offset to handle negative coordinates
    offset = 1.2 * scale_factor  # Convert -1.2 to 0
    # Scale and offset the start and goal positions

    # Determine the grid size based on the maximum extent of the positions
    max_x = 1.2 * scale_factor + offset
    max_y = 1.2 * scale_factor + offset
    grid_width = int(max_x) + 1
    grid_height = int(max_y) + 1
    matrix = [[1 for _ in range(grid_width)] for _ in range(grid_height)]
    # Mark obstacles in the grid
    for fruit in fruits_true_pos:
        x, y = int(fruit[0] * scale_factor + offset), int(fruit[1] * scale_factor + offset)
        for dx in range(-buffer_radius, buffer_radius + 1):
            for dy in range(-buffer_radius, buffer_radius + 1):
                if 0 <= x + dx < grid_width and 0 <= y + dy < grid_height:
                    matrix[y + dy][x + dx] = 0  # Mark as obstacle

    for aruco in aruco_true_pos:
        x, y = int(aruco[0] * scale_factor + offset), int(aruco[1] * scale_factor + offset)
        for dx in range(-buffer_radius, buffer_radius + 1):
            for dy in range(-buffer_radius, buffer_radius + 1):
                if 0 <= x + dx < grid_width and 0 <= y + dy < grid_height:
                    matrix[y + dy][x + dx] = 0  # Mark as obstacle
    return matrix