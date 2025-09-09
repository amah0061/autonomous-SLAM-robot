# detect ARUCO markers and estimate their positions
import numpy as np
import cv2
import os, sys

sys.path.insert(0, "{}/util".format(os.getcwd()))
import util.measure as measure

class aruco_detector:
    def __init__(self, robot, marker_length=0.07):
        self.camera_matrix = robot.camera_matrix
        self.distortion_params = robot.camera_dist

        self.marker_length = marker_length 
        self.aruco_params = cv2.aruco.DetectorParameters() # updated to work with newer OpenCV
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100) # updated to work with newer OpenCV
    
    def cube_center_from_face(self, rvec, tvec):
        """Shift from face-centre to cube-centre along -Z axis of the face."""
        R, _ = cv2.Rodrigues(rvec.reshape(3,))
        return tvec.reshape(3,) - R @ np.array([0.0, 0.0, self.marker_length/2.0])

    def detect_marker_positions(self, img):
        # Perform detection
        corners, ids, rejected = cv2.aruco.detectMarkers(
            img, self.aruco_dict, parameters=self.aruco_params)

        if ids is None:
            return [], img

        # Pose estimation (face-centres)
        out = cv2.aruco.estimatePoseSingleMarkers(
            corners, self.marker_length, self.camera_matrix, self.distortion_params)
        rvecs, tvecs = out[:2]  # works for both 2- or 3-return versions

        # Compute the marker (cube centre) positions
        measurements = []
        seen_ids = []
        for i in range(len(ids)):
            idi = int(ids[i,0])
            # Some markers appear multiple times but should only be handled once.
            if idi in seen_ids:
                continue
            else:
                seen_ids.append(idi)

            # Take cube centre instead of face centre
            mask = (ids.ravel() == idi)
            t_cubes = [self.cube_center_from_face(rvecs[j,0,:], tvecs[j,0,:]) for j in np.where(mask)[0]]
            t_cube_mean = np.mean(np.vstack(t_cubes), axis=0)

            # Convert camera (x,y,z) -> body 2D: (x_fwd = z_cam, y_left = -x_cam)
            lm_bff2d = np.array([[t_cube_mean[2]],[-t_cube_mean[0]]])

            lm_measurement = measure.Marker(lm_bff2d, idi)
            measurements.append(lm_measurement)
        
        # Draw markers on image copy
        img_marked = img.copy()
        cv2.aruco.drawDetectedMarkers(img_marked, corners, ids)

        return measurements, img_marked
