# estimate the pose of target objects detected
import numpy as np
import json
import os
import ast
import cv2
from YOLO.detector import Detector
from typing import Dict, List, Tuple, Any
import math


# list of target fruits and vegs types
# Make sure the names are the same as the ones used in your YOLO model
TARGET_TYPES = ['orange', 'lemon', 'pear', 'tomato', 'capsicum', 'potato', 'pumpkin', 'garlic']


def estimate_pose(camera_matrix, obj_info, robot_pose, verbose: bool = False):
    """
    Estimate the world-frame pose of a detected object using its bounding box and the robot pose.

    Inputs:
        camera_matrix: 3x3 intrinsic matrix from calibration (np.ndarray or list[list[float]]).
        obj_info: [label, [x, y, width, height]] for a single detection.
        robot_pose: [x, y, theta] robot pose in world frame (floats or numpy scalars).
        verbose: if True, prints intermediate computation details.

    Outputs:
        dict with keys {'x', 'y'} giving object position in world frame (floats, meters).
    """
    # read in camera matrix (from camera calibration results)
    focal_length = camera_matrix[0][0]

    # there are 8 possible types of fruits and vegs
    ######### Replace with your codes #########
    # TODO: measure actual sizes of targets [width, depth, height] and update the dictionary of true target dimensions
    target_dimensions_dict = {'orange': [0.075,0.075,0.076], 'lemon': [0.072,0.05,0.05], 
                                'pear': [0.08,0.08,0.105], 'tomato': [0.069,0.070,0.065], 
                                'capsicum': [0.083,0.084,0.1], 'potato': [0.097,0.069,0.06], 
                                'pumpkin': [0.08,0.08,0.072], 'garlic': [0.06,0.061,0.078]}
    #########

    # estimate target pose using bounding box and robot pose
    target_class = obj_info[0]     # get predicted target label of the box
    target_box = obj_info[1]       # get bounding box measures: [x,y,width,height]
    true_height = target_dimensions_dict[target_class][2]   # look up true height of by class label

    # compute pose of the target based on bounding box info, true object height, and robot's pose
    pixel_height = target_box[3]
    pixel_center = target_box[0]
    distance = true_height/pixel_height * focal_length  # estimated distance between the robot and the centre of the image plane based on height
    # training image size 320x240p
    image_width = 320 # change this if your training image is in a different size (check details of pred_0.png taken by your robot)
    x_shift = image_width/2 - pixel_center              # x distance between bounding box centre and centreline in camera view
    theta = np.arctan(x_shift/focal_length)     # angle of object relative to the robot
    ang = theta + robot_pose[2]     # angle of object in the world frame
    
    # relative object location
    distance_obj = distance/np.cos(theta) # relative distance between robot and object
    x_relative = distance_obj * np.cos(theta) # relative x pose
    y_relative = distance_obj * np.sin(theta) # relative y pose
    relative_pose = {'x': x_relative, 'y': y_relative}
    if verbose:
        print(f"Distance to object: {distance_obj}")
        print(f'relative_pose: {relative_pose}')

    # location of object in the world frame using rotation matrix
    # ensure robot pose values are plain floats
    rx = float(np.asarray(robot_pose[0]).reshape(-1)[0])
    ry = float(np.asarray(robot_pose[1]).reshape(-1)[0])
    rtheta = float(np.asarray(robot_pose[2]).reshape(-1)[0])

    delta_x_world = x_relative * np.cos(rtheta) - y_relative * np.sin(rtheta)
    delta_y_world = x_relative * np.sin(rtheta) + y_relative * np.cos(rtheta)
    # add robot pose with delta target pose
    target_pose = {'y': float(ry + delta_y_world),
                    'x': float(rx + delta_x_world)}
    if verbose:
        print(f'target_pose: {target_pose}')

    return target_pose


def merge_estimations(target_pose_dict):
    """
    Merge multiple pose estimates per class into clustered, averaged world-frame positions.

    Inputs:
        target_pose_dict: dict mapping e.g. 'orange_0' -> {'x': float, 'y': float}

    Outputs:
        dict mapping e.g. 'orange_0' -> {'x': float, 'y': float} with merged clusters per class.
    """
    target_est = {}

    ######### Replace with your codes #########
    # TODO: replace it with a solution to merge the multiple occurrences of the same class type (e.g., by a distance threshold)
    # create a dictionary for the classes and poses
    grouped = {}
    
    # split the classes and poses and add them to the dictionary (sorting the poses by class)
    for key, pose in target_pose_dict.items():  # separate the classes and estimated poses from input data
        cls = key.split("_")[0] # the classes come in as "orange_0, orange_1, etc." so split at the _ and get the 0th index (class name)
        if cls not in grouped:  # if class isn't already in dictionary 'grouped'
            grouped[cls] = []   # append class to 'grouped' with empty list
        grouped[cls].append([pose["y"], pose["x"]]) # add y and x pose estimate to dictionary

    # use for loop to iterate through all the poses for each class
    list_overall = []
    for cls, poses in grouped.items():
        poses = np.array(poses)
        merged = []
        used = []

        # create for loop to get pose and append to a new cluster if not already used
        for i, pose1 in enumerate(poses):
            if i in used:   # if pose position in used list continue
                continue
            cluster = [pose1]   # add pose to a new cluster
            used.append(i)  # append to used list

            # use another for loop and iterate through all poses and compare euclidean distance with pose1
            for j, pose2 in enumerate(poses):
                if j in used:   # if the pose is in used list (has been added to a different cluster) continue
                    continue
                if np.linalg.norm(pose1 - pose2) < 0.25:    # if distance between 2 estimates is less than 15cm most likely the same fruit/veg
                    cluster.append(pose2)   # append to cluster
                    used.append(j)  # append to used list

            # average the cluster
            cluster_mean = np.mean(cluster, axis=0)
            merged.append({"y": cluster_mean[0], "x": cluster_mean[1]})
        list_overall.append(merged)

    for key, poses in zip(grouped.keys(), list_overall):
        for i, xy in enumerate(poses):
            new_key = f"{key}_{i}"
            target_est[new_key] = xy
        #new_key = f"{cls}_{i}"   # assign index i for each class instance
        #target_est[new_key] = {"y": y, "x": x}

    #########

    return target_est


# ------------------------------ Real-time Estimator API ------------------------------
class RealTimeTargetPoseEstimator:
    """
    Maintains persistent world-frame estimates of detected objects across frames.

    Usage:
        est = RealTimeTargetPoseEstimator(camera_matrix_path, yolo_model_path)
        tracks = est.process_frame(image, robot_pose)

    Returns per-frame:
        {
          'orange': [{'id': 'orange_0', 'x': 0.5, 'y': -0.2, 'age': 12, 'missed': 0}],
          'lemon': [...]
        }
    """

    def __init__(self,
                 camera_matrix_path: str = None,
                 yolo_model_path: str = None,
                 camera_matrix: np.ndarray = None,
                 max_missed: int = 10,
                 associate_threshold_m: float = 0.3):
        """
        Initialize the real-time estimator and detector.

        Inputs:
            camera_matrix_path: path to intrinsic matrix CSV/TXT (used if camera_matrix not provided).
            yolo_model_path: path to YOLO model weights (.pt).
            camera_matrix: optional 3x3 intrinsic matrix (np.ndarray) to bypass file load.
            max_missed: frames a track can be unobserved before deletion.
            associate_threshold_m: max distance (m) to associate detection to an existing track.

        Outputs:
            None. Raises ValueError if required inputs are missing.
        """
        if camera_matrix is None and camera_matrix_path is None:
            raise ValueError("Provide camera_matrix or camera_matrix_path")
        self.camera_matrix = camera_matrix if camera_matrix is not None else np.loadtxt(camera_matrix_path, delimiter=',')

        if yolo_model_path is None:
            raise ValueError("Provide yolo_model_path")
        self.detector = Detector(yolo_model_path)

        self.max_missed = max_missed
        self.associate_threshold = associate_threshold_m

        # tracks: id -> dict(class, x, y, age, missed)
        self.tracks: Dict[str, Dict[str, Any]] = {}
        self.next_id_per_class: Dict[str, int] = {t: 0 for t in TARGET_TYPES}

    def _estimate_world_pose(self, detection: List[Any], robot_pose: List[float]) -> Tuple[str, float, float]:
        """
        Convert a single detection to world-frame coordinates.

        Inputs:
            detection: [label, [x, y, width, height]] from detector.
            robot_pose: [x, y, theta] robot pose.

        Outputs:
            tuple (class_name: str, x_world: float, y_world: float)
        """
        cls = detection[0]
        pose = estimate_pose(self.camera_matrix, detection, robot_pose, verbose=False)
        return cls, float(pose['x']), float(pose['y'])

    def _associate(self, cls: str, x: float, y: float) -> str:
        """
        Associate a world-frame detection to an existing track of the same class.

        Inputs:
            cls: class label string.
            x, y: world-frame coordinates of the detection.

        Outputs:
            track id string (existing or newly created).
        """
        # find nearest existing track with same class within threshold
        best_id = None
        best_dist = float('inf')
        for tid, t in self.tracks.items():
            if t['class'] != cls:
                continue
            dx = t['x'] - x
            dy = t['y'] - y
            d = math.hypot(dx, dy)
            if d < best_dist:
                best_dist = d
                best_id = tid
        if best_id is not None and best_dist <= self.associate_threshold:
            return best_id
        # create new track id
        idx = self.next_id_per_class.get(cls, 0)
        self.next_id_per_class[cls] = idx + 1
        return f"{cls}_{idx}"

    def process_frame(self, image: np.ndarray, robot_pose: List[float]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Run detection on a frame, update tracks, and return current per-class world positions.

        Inputs:
            image: BGR image (np.ndarray) from robot camera.
            robot_pose: [x, y, theta] in world frame (meters, radians).

        Outputs:
            dict mapping class -> list of track dicts: {'id', 'x', 'y', 'age', 'missed'}
        """
        # run detector
        detections, _ = self.detector.detect_single_image(image)

        # mark all tracks as not-updated this frame
        for t in self.tracks.values():
            t['updated'] = False

        # update or create tracks for detections
        for det in detections:
            cls, xw, yw = self._estimate_world_pose(det, robot_pose)
            tid = self._associate(cls, xw, yw)
            if tid in self.tracks:
                # simple exponential smoothing towards new detection
                prev_x, prev_y = self.tracks[tid]['x'], self.tracks[tid]['y']
                alpha = 0.5
                self.tracks[tid]['x'] = alpha * xw + (1 - alpha) * prev_x
                self.tracks[tid]['y'] = alpha * yw + (1 - alpha) * prev_y
                self.tracks[tid]['age'] += 1
                self.tracks[tid]['missed'] = 0
                self.tracks[tid]['updated'] = True
            else:
                self.tracks[tid] = {
                    'id': tid,
                    'class': cls,
                    'x': xw,
                    'y': yw,
                    'age': 1,
                    'missed': 0,
                    'updated': True,
                }

        # decay tracks not seen this frame
        to_delete = []
        for tid, t in self.tracks.items():
            if not t.get('updated', False):
                t['missed'] += 1
                t['age'] += 1
                if t['missed'] > self.max_missed:
                    to_delete.append(tid)
        for tid in to_delete:
            del self.tracks[tid]

        # format output grouped by class
        out: Dict[str, List[Dict[str, Any]]] = {}
        for t in self.tracks.values():
            out.setdefault(t['class'], []).append({
                'id': t['id'],
                'x': t['x'],
                'y': t['y'],
                'age': t['age'],
                'missed': t['missed'],
            })
        return out

# main loop
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))     # get current script directory (TargetPoseEst.py)

    # read in camera matrix
    fileK = f'{script_dir}/calibration/param/intrinsic.txt'
    camera_matrix = np.loadtxt(fileK, delimiter=',')

    # init YOLO model
    model_path = f'{script_dir}/YOLO/model/yolov8_model.pt'
    yolo = Detector(model_path)

    # create a dictionary of all the saved images with their corresponding robot pose
    image_poses = {}
    with open(f'{script_dir}/lab_output/images.txt') as fp:
        for line in fp.readlines():
            pose_dict = ast.literal_eval(line)
            image_poses[pose_dict['imgfname']] = pose_dict['pose']

    # estimate pose of targets in each image
    target_pose_dict = {}
    detected_type_list = []
    for image_path in image_poses.keys():
        input_image = cv2.imread(image_path)
        bounding_boxes, bbox_img = yolo.detect_single_image(input_image)
        # cv2.imshow('bbox', bbox_img)
        # cv2.waitKey(0)
        robot_pose = image_poses[image_path]

        for detection in bounding_boxes:
            # count the occurrence of each target type
            occurrence = detected_type_list.count(detection[0])
            target_pose_dict[f'{detection[0]}_{occurrence}'] = estimate_pose(camera_matrix, detection, robot_pose)

            detected_type_list.append(detection[0])

    # merge the estimations of the targets so that there are at most 3 estimations of each target type
    target_est = {}
    target_est = merge_estimations(target_pose_dict)
    # save target pose estimations
    with open(f'{script_dir}/lab_output/targets.txt', 'w') as fo:
        json.dump(target_est, fo, indent=4)

    print('Estimations saved!')
