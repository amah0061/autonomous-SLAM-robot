# detect ARUCO markers and estimate their positions
import numpy as np
import cv2
import os, sys

sys.path.insert(0, "{}/util".format(os.getcwd()))
import util.measure as measure

class aruco_detector:
    def __init__(self, robot, marker_length, aruco_cube_length):
        self.camera_matrix = robot.camera_matrix
        self.distortion_params = robot.camera_dist

        self.marker_length = marker_length
        self.aruco_cube_length = aruco_cube_length
        self.aruco_params = cv2.aruco.DetectorParameters() # updated to work with newer OpenCV
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100) # updated to work with newer OpenCV
    
    def detect_marker_positions(self, img):
        # Perform detection
        corners, ids, rejected = cv2.aruco.detectMarkers(
            img, self.aruco_dict, parameters=self.aruco_params) #-y,z,x
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            corners, self.marker_length, self.camera_matrix, self.distortion_params)
        transformed_tvecs = []
        #print(tvecs, "tvecs0")

        #print(tvecs, "tvecs1")
        
        if ids is None:
            return [], img
        
        for i in range(len(ids)):
            R, _ = cv2.Rodrigues(rvecs[i])
            marker_pos = tvecs[i].reshape(3, 1)
            face_to_center = np.array([[0], [0], [-self.aruco_cube_length/2]])  # Use marker_length, negative Z
            cube_center_camera = marker_pos + R @ face_to_center
            
            transformed_tvecs.append(cube_center_camera.flatten())
        
        # Replace tvecs with transformed positions
        tvecs = np.array(transformed_tvecs).reshape(-1, 1,3)
        # Compute the marker positions
        measurements = []
        seen_ids = []
        for i in range(len(ids)):
            idi = ids[i,0]
            # Some markers appear multiple times but should only be handled once.
            if idi in seen_ids:
                continue
            else:
                seen_ids.append(idi)
            #print(tvecs, "tvecs") # -y, z, x
            lm_tvecs = tvecs[ids == idi].T
            #print(lm_tvecs, "lm_tvecs")
            lm_bff2d = np.block([[lm_tvecs[2,:]],[-lm_tvecs[0,:]]]) # x, y
            #print(lm_bff2d, "lm_bff2d")
            lm_bff2d = np.mean(lm_bff2d, axis=1).reshape(-1,1)
            #print(lm_bff2d, f"{idi} lm_bff2d av")

            # Lower covariance = trust camera more
            measurement_covariance = 0.01 * np.eye(2)  # Reduce from default (usually ~0.1)
            lm_measurement = measure.Marker(lm_bff2d, idi, measurement_covariance)
            measurements.append(lm_measurement)
        
        # Draw markers on image copy
        img_marked = img.copy()
        cv2.aruco.drawDetectedMarkers(img_marked, corners, ids)

        return measurements, img_marked

    def return_angle(self, img):
        # Perform detection
        corners, ids, rejected = cv2.aruco.detectMarkers(
            img, self.aruco_dict, parameters=self.aruco_params) #-y,z,x
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            corners, self.marker_length, self.camera_matrix, self.distortion_params)

        if rvecs is None:
            return None
        return rvecs[0][0][2]