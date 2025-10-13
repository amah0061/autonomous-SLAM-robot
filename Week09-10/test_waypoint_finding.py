#!/usr/bin/env python3
"""
Example script to test the waypoint finding functionality.
Run this to visualize the waypoint finding process with pygame.
"""

import numpy as np
import sys
import os

# Add the current directory to the path so we can import our modules
sys.path.insert(0, os.getcwd())

from pathGenerator import pathGenerator
from vector_helpers import clamp_angle

class MockParent:
    """Mock parent class to simulate the navigation system"""
    def __init__(self):
        self.aruco_buffer_m = 0.2
        self.fruit_buffer_navigation_m = 0.15
        self.fruit_buffer_collection_m = 0.1
        self.astar_scale_factor = 100
        
        # Mock operate object
        self.operate = MockOperate()

class MockOperate:
    """Mock operate class to simulate the SLAM system"""
    def __init__(self):
        self.ekf = MockEKF()
        self.target_est = {
            'apple': {'x': 0.5, 'y': 0.3},
            'banana': {'x': -0.4, 'y': 0.6},
            'orange': {'x': 0.2, 'y': -0.5}
        }

class MockEKF:
    """Mock EKF class to simulate SLAM landmarks"""
    def __init__(self):
        # Mock ARUCO markers (2xN array)
        self.markers = np.array([
            [0.8, -0.3, 0.1],   # x coordinates
            [0.2, 0.7, -0.4]    # y coordinates
        ])
        self.taglist = [1, 2, 3]  # ARUCO tag numbers

def main():
    """Main function to run the waypoint finding test"""
    print("Starting waypoint finding test...")
    
    # Create mock parent and path generator
    parent = MockParent()
    path_gen = pathGenerator(
        parent=parent,
        grid_width=2.4,
        grid_height=2.4,
        x_distance_from_origin_m=1.2,
        y_distance_from_origin_m=1.2,
        poly_epsilon_ratio=5,
        max_path_length_m=0.1,
        astar_scale_factor=100,
        aruco_buffer_m=0.2,
        fruit_buffer_navigation_m=0.15,
        fruit_buffer_collection_m=0.1,
        allow_diagonal_movement=None
    )
    
    # Get target and ARUCO data
    target_est = parent.operate.target_est
    aruco_markers = parent.operate.ekf.markers
    taglist = parent.operate.ekf.taglist
    
    print(f"Testing with {len(target_est)} targets and {aruco_markers.shape[1]} ARUCO markers")
    print("Targets:", list(target_est.keys()))
    print("ARUCO tags:", taglist)
    
    # Run the test
    try:
        valid_waypoints, invalid_waypoints = path_gen.test_waypoint_finding(
            target_est=target_est,
            aruco_markers=aruco_markers,
            taglist=taglist,
            target_list=None,  # Test all targets
            fov_degrees=90,
            aruco_min_dist=0.25,
            aruco_max_dist=2.4,
            target_min_dist=0.2,
            target_max_dist=1.2
        )
        
        print(f"\nTest completed!")
        print(f"Valid waypoints found: {len(valid_waypoints)}")
        print(f"Invalid waypoints: {len(invalid_waypoints)}")
        
        # Print some statistics
        if valid_waypoints:
            print("\nValid waypoints:")
            for i, wp in enumerate(valid_waypoints[:5]):  # Show first 5
                print(f"  {i+1}. Target: {wp['target']}, ARUCO: {wp['visible_aruco']}, "
                      f"Pos: ({wp['pos'][0]:.3f}, {wp['pos'][1]:.3f})")
        
        # Print rejection reasons
        rejection_reasons = {}
        for wp in invalid_waypoints:
            reason = wp['reason']
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
        
        print(f"\nRejection reasons:")
        for reason, count in rejection_reasons.items():
            print(f"  {reason}: {count} waypoints")
            
    except Exception as e:
        print(f"Error during test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
