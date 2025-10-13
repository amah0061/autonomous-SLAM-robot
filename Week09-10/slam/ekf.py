import numpy as np
from slam.mapping_utils import MappingUtils
import cv2
import math
import pygame
from vector_helpers import clamp_angle
class EKF:
    # Implementation of an EKF for SLAM
    # The state is ordered as [x; y; theta; l1x; l1y; ...; lnx; lny]

    ##########################################
    # Utility
    # Add outlier rejection here
    ##########################################

    def __init__(self, parent, robot, camera_distance_from_robot_center_m):
        # State components
        self.robot = robot
        self.markers = np.zeros((2,0))
        self.taglist = []
        self.parent = parent
        # Covariance matrix - Initialize with some uncertainty for robot pose
        self.P = np.eye(3) * 0.1  # 10cm initial uncertainty
        self.init_lm_cov = 1e2 # Reduce to trust initial camera measurements more
        self.robot_init_state = None
        self.lm_pics = []
        for i in range(1, 11):
            f_ = f'./pics/8bit/lm_{i}.png'
            self.lm_pics.append(pygame.image.load(f_))
        f_ = f'./pics/8bit/lm_unknown.png'
        self.lm_pics.append(pygame.image.load(f_))
        self.pibot_pic = pygame.image.load(f'./pics/8bit/pibot_top.png')
        self.camera_distance_from_robot_center_m = camera_distance_from_robot_center_m

    def reset(self):
        self.robot.state = np.zeros((3, 1))
        self.markers = np.zeros((2,0))
        self.taglist = []
        # Covariance matrix - Initialize with some uncertainty for robot pose
        self.P = np.eye(3) * 0.1  # 10cm initial uncertainty
        self.init_lm_cov = 1e1  # Reduce to trust initial camera measurements more
        self.robot_init_state = None

    def number_landmarks(self):
        return int(self.markers.shape[1])

    def get_state_vector(self):
        state = np.concatenate(
            (self.robot.state, np.reshape(self.markers, (-1,1), order='F')), axis=0)
        return state
    
    def set_state_vector(self, state):
        self.robot.state = state[0:3,:]
        self.markers = np.reshape(state[3:,:], (2,-1), order='F')
    
    def save_map(self, fname="slam_map.txt"):
        if self.number_landmarks() > 0:
            utils = MappingUtils(self.markers, self.P[3:,3:], self.taglist)
            utils.save(fname)

    def recover_from_pause(self, measurements):
        if not measurements:
            return False
        else:
            lm_new = np.zeros((2,0))
            lm_prev = np.zeros((2,0))
            tag = []
            for lm in measurements:
                if lm.tag in self.taglist:
                    lm_new = np.concatenate((lm_new, lm.position), axis=1)
                    tag.append(int(lm.tag))
                    lm_idx = self.taglist.index(lm.tag)
                    lm_prev = np.concatenate((lm_prev,self.markers[:,lm_idx].reshape(2, 1)), axis=1)
            if int(lm_new.shape[1]) > 2:
                R,t = self.umeyama(lm_new, lm_prev)
                theta = math.atan2(R[1][0], R[0][0])
                self.robot.state[:2]=t[:2]
                self.robot.state[2]=theta
                return True
            else:
                return False
        
    ##########################################
    # EKF functions
    # Tune your SLAM algorithm here
    # ########################################

    # the prediction step of EKF
    def predict(self, raw_drive_meas):
        F = self.state_transition(raw_drive_meas)

        self.robot.drive(raw_drive_meas) # Updates robot's position based on driving data
        # TODO: add your codes here to complete the prediction step
        Q = self.predict_covariance(raw_drive_meas)

        # Propagate covariance
        if abs(raw_drive_meas.left_speed) >= 1e-8 and abs(raw_drive_meas.right_speed) >= 1e-8:
            self.P = F @ self.P @ F.T + Q

    # the update step of EKF
    def update(self, measurements):
        if not measurements:
            return
        
        # Construct measurement index list
        tags = [lm.tag for lm in measurements]
        idx_list = [self.taglist.index(tag) for tag in tags]

        # Stack measurements and set covariance
        z = np.concatenate([lm.position.reshape(-1,1) for lm in measurements], axis=0)
        R = np.zeros((2*len(measurements),2*len(measurements)))
        for i in range(len(measurements)):
            R[2*i:2*i+2,2*i:2*i+2] = measurements[i].covariance

        # Compute own measurements
        z_hat = self.robot.measure(self.markers, idx_list)
        z_hat = z_hat.reshape((-1,1),order="F")
        H = self.robot.derivative_measure(self.markers, idx_list)

        x = self.get_state_vector()

        # Compute Kalman gain with numerical stability
        S = H @ self.P @ H.T + R
        try:
            # Use pseudo-inverse for numerical stability
            K = self.P @ H.T @ np.linalg.pinv(S)
        except np.linalg.LinAlgError:
            # Fallback to regular inverse if pseudo-inverse fails
            K = self.P @ H.T @ np.linalg.inv(S)
        
        # Compute innovation (measurement residual)
        innovation = z - z_hat
        
        # Apply Kalman gain to get state correction
        kalman_filt = K @ innovation
        
        # Limit the maximum correction to prevent excessive movements
        max_correction = 0.1  # Maximum 10cm correction per update
        correction_norm = np.linalg.norm(kalman_filt[0:3])
        max_angle_correction = np.deg2rad(3)  # Maximum 5 degrees per update
        theta_correction = kalman_filt[2, 0]

        if correction_norm > max_correction:
            kalman_filt[0:3] = kalman_filt[0:3] * (max_correction / correction_norm)
            print(f"Warning: State correction limited from {correction_norm:.4f} to {max_correction:.4f}")
        
        # Limit angle correction separately
        if abs(theta_correction) > max_angle_correction:
            pass#kalman_filt[2, 0] = np.sign(theta_correction) * max_angle_correction
            print(f"Warning: Angle correction limited from {np.rad2deg(abs(theta_correction)):.2f}° to {np.rad2deg(max_angle_correction):.2f}°")

        # Update the entire state vector (robot + landmarks)
        x += kalman_filt
        
        # Update covariance matrix using Joseph form for numerical stability
        KH = K @ H
        I_KH = np.eye(KH.shape[0]) - KH
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        # Debug prints (can be removed in production)
        print(f"Innovation norm: {np.linalg.norm(innovation):.4f}")
        print(f"Kalman gain norm: {np.linalg.norm(K):.4f}")
        print(f"State correction norm: {np.linalg.norm(kalman_filt):.4f}")
        
        self.set_state_vector(x) # Updates marker and robot poses based on the values in the state vector 'x'

    def state_transition(self, raw_drive_meas):
        n = self.number_landmarks()*2 + 3
        F = np.eye(n)
        F[0:3,0:3] = self.robot.derivative_drive(raw_drive_meas)
        return F
    
    def predict_covariance(self, raw_drive_meas):
        n = self.number_landmarks()*2 + 3
        Q = np.zeros((n,n))
        Q[0:3,0:3] = self.robot.covariance_drive(raw_drive_meas) + 0.1*np.eye(3)  # Increase to trust odometry less
        return Q

    def add_landmarks(self, measurements):
        if not measurements:
            return

        th = self.robot.state[2]
        robot_xy = self.robot.state[0:2,:]
        R_theta = np.block([[np.cos(th), -np.sin(th)],[np.sin(th), np.cos(th)]])

        # Add new landmarks to the state
        for lm in measurements:
            if lm.tag in self.taglist:
                # ignore known tags
                continue
            
            lm_bff = lm.position
            lm_bff[0] += self.camera_distance_from_robot_center_m
            lm_inertial = robot_xy + R_theta @ lm_bff

            self.taglist.append(int(lm.tag))
            self.markers = np.concatenate((self.markers, lm_inertial), axis=1)
            # Create a simple, large covariance to be fixed by the update step
            self.P = np.concatenate((self.P, np.zeros((2, self.P.shape[1]))), axis=0)
            self.P = np.concatenate((self.P, np.zeros((self.P.shape[0], 2))), axis=1)
            self.P[-2,-2] = self.init_lm_cov**2
            self.P[-1,-1] = self.init_lm_cov**2

    ##########################################
    ##########################################
    ##########################################

    @staticmethod
    def umeyama(from_points, to_points):

    
        assert len(from_points.shape) == 2, \
            "from_points must be a m x n array"
        assert from_points.shape == to_points.shape, \
            "from_points and to_points must have the same shape"
        
        N = from_points.shape[1]
        m = 2
        
        mean_from = from_points.mean(axis = 1).reshape((2,1))
        mean_to = to_points.mean(axis = 1).reshape((2,1))
        
        delta_from = from_points - mean_from # N x m
        delta_to = to_points - mean_to       # N x m
        
        cov_matrix = delta_to @ delta_from.T / N
        
        U, d, V_t = np.linalg.svd(cov_matrix, full_matrices = True)
        cov_rank = np.linalg.matrix_rank(cov_matrix)
        S = np.eye(m)
        
        if cov_rank >= m - 1 and np.linalg.det(cov_matrix) < 0:
            S[m-1, m-1] = -1
        elif cov_rank < m-1:
            raise ValueError("colinearility detected in covariance matrix:\n{}".format(cov_matrix))
        
        R = U.dot(S).dot(V_t)
        t = mean_to - R.dot(mean_from)
    
        return R, t

    # Plotting functions
    # ------------------
    @ staticmethod
    def to_im_coor(xy, res, m2pixel):
        w, h = res
        x, y = xy
        x_im = int(-x*m2pixel+w/2.0)
        y_im = int(y*m2pixel+h/2.0)
        return (x_im, y_im)
    
    def square_points(self, center, radius, rotation=0):
        """
        Generate the vertices of a square.
        center: (x, y) coordinates of the center
        radius: distance from center to any edge
        rotation: rotation angle in degrees
        """
        cx, cy = center
        # Convert radius to half-width/height for square
        half_size = int(radius)
        
        # Define square corners (before rotation)
        corners = [
            [cx - half_size, cy - half_size],  # top-left
            [cx + half_size, cy - half_size],  # top-right
            [cx + half_size, cy + half_size],  # bottom-right
            [cx - half_size, cy + half_size]   # bottom-left
        ]
        
        if rotation != 0:
            # Apply rotation if needed
            angle_rad = np.deg2rad(rotation)
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            
            rotated_corners = []
            for x, y in corners:
                # Translate to origin, rotate, translate back
                x_rel = x - cx
                y_rel = y - cy
                x_rot = x_rel * cos_a - y_rel * sin_a
                y_rot = x_rel * sin_a + y_rel * cos_a
                rotated_corners.append([int(x_rot + cx), int(y_rot + cy)])
            return np.array(rotated_corners, dtype=np.int32)
        else:
            return np.array(corners, dtype=np.int32)

    def draw_slam_state(self, res = (320, 500), not_pause=True, fruit_list=None, fruit_true_pos=None, path=np.array([]), waypoint=None, candidate_point=None):
        # use these
        self.parent.parent.aruco_buffer_m # for red square around markers
        self.parent.parent.fruit_buffer_collection_m # for the red square
        self.parent.parent.fruit_buffer_navigation_m # for the green square

        # Draw landmarks
        m2pixel = 100
        if not_pause:
            bg_rgb = np.array([213, 213, 213]).reshape(1, 1, 3)
        else:
            bg_rgb = np.array([120, 120, 120]).reshape(1, 1, 3)
        canvas = np.ones((res[1], res[0], 3))*bg_rgb.astype(np.uint8)
        # in meters, 
        lms_xy = self.markers[:2, :]
        robot_xy = self.robot.state[:2, 0].reshape((2, 1))
        lms_xy = lms_xy - robot_xy
        robot_xy = robot_xy*0
        robot_theta = self.robot.state[2,0]
        # plot robot
        start_point_uv = self.to_im_coor((0, 0), res, m2pixel)
        #print(start_point_uv, "start robot")
        p_robot = self.P[0:2,0:2]
        axes_len,angle = self.make_ellipse(p_robot)
        canvas = cv2.ellipse(canvas, start_point_uv, 
                    (int(axes_len[0]*m2pixel), int(axes_len[1]*m2pixel)),
                    angle, 0, 360, (0, 30, 56), 1)
        # draw landmards
        if self.number_landmarks() > 0:
            for i in range(len(self.markers[0,:])):
                xy = (lms_xy[0, i], lms_xy[1, i])
                coor_ = self.to_im_coor(xy, res, m2pixel)
                # plot covariance
                Plmi = self.P[3+2*i:3+2*(i+1),3+2*i:3+2*(i+1)]
                axes_len, angle = self.make_ellipse(Plmi)
                canvas = cv2.ellipse(canvas, coor_, 
                    (int(axes_len[0]*m2pixel), int(axes_len[1]*m2pixel)),
                    angle, 0, 360, (211, 211, 211), 1)

                radius_px = int(round(self.parent.parent.aruco_buffer_m * m2pixel))
                square_pts = self.square_points(coor_, radius_px)
                cv2.polylines(canvas, [square_pts], isClosed=True, color=(255, 0, 0), thickness=1)

        surface = pygame.surfarray.make_surface(np.rot90(canvas))
        surface = pygame.transform.flip(surface, True, False)
        surface.blit(self.rot_center(self.pibot_pic, robot_theta*57.3),
                    (start_point_uv[0]-15, start_point_uv[1]-15))
        if self.number_landmarks() > 0:
            for i in range(len(self.markers[0,:])):
                xy = (lms_xy[0, i], lms_xy[1, i])
                coor_ = self.to_im_coor(xy, res, m2pixel)
                try:
                    surface.blit(self.lm_pics[self.taglist[i]-1],
                    (coor_[0]-5, coor_[1]-5))
                except IndexError:
                    surface.blit(self.lm_pics[-1],
                    (coor_[0]-5, coor_[1]-5))

        # draw vegies and path
                # fruits and veggies
        font = pygame.font.Font(None, 24)
        radius_in_pixels = int(0.3 * 100)
        for fruit, pos in zip(fruit_list, fruit_true_pos):
            # Transform the position to the canvas coordinates
            pos = pos.reshape((2, 1)) - self.robot.state[:2, 0].reshape((2, 1))
            x, y = self.to_im_coor(pos, res, m2pixel)
            
            pygame.draw.circle(surface, (255, 0, 255),(x, y), 5)  # Draw a red circle for each fruit
            
            radius_green_square = int(round(self.parent.parent.fruit_buffer_navigation_m * m2pixel))
            square_green = self.square_points((x, y), radius_green_square)
            pygame.draw.polygon(surface, (0, 255, 0), square_green, width=1)
            
            radius_red_square = int(round(self.parent.parent.fruit_buffer_collection_m * m2pixel))
            square_red = self.square_points((x, y), radius_red_square)
            pygame.draw.polygon(surface, (255, 0, 0), square_red, width=1)
            
            text_surface = font.render(fruit, False, (0, 0, 0))  # White text
            surface.blit(text_surface, (x + 5, y + 5))  # Offset the text slightly from the circle
        try:
            if path.shape[0] > 0:
                path_points = [self.to_im_coor(np.array(pos).reshape((2, 1)) - self.robot.state[:2, 0].reshape((2, 1)), res, m2pixel) for pos in path]
                for point in path_points:
                    pygame.draw.circle(surface, (0, 0, 255), point, 1)  # Blue circle with 2 pixel radius
        except:
            pass
        
        # Draw waypoint arrow if waypoint is provided
        if waypoint is not None and len(waypoint) >= 3:  # Ensure waypoint has x, y, theta
            pos = np.array(waypoint).reshape((3, 1))-self.robot.state[:3, 0].reshape((3, 1))
            pos[2] = clamp_angle(pos[2].item())
            pos[:2] = np.array(self.to_im_coor(pos[:2], res, m2pixel)).reshape((2, 1))
            # Convert waypoint to pixel coordinates (same as EKF scaling)
            waypoint_px_x, waypoint_px_y = pos[0].item(), pos[1].item()
            waypoint_theta = np.pi-waypoint[2]
            # Draw waypoint as a small arrow
            arrow_length = 10
            arrow_width = 1
            
            # Calculate arrow head points
            end_x = waypoint_px_x + arrow_length * np.cos(waypoint_theta)
            end_y = waypoint_px_y + arrow_length * np.sin(waypoint_theta)
            
            # Draw arrow line
            pygame.draw.line(surface, (255, 0, 0), (waypoint_px_x, waypoint_px_y), (end_x, end_y), arrow_width)
            # Draw arrow head
            head_length = 4
            head_angle = np.pi / 6  # 30 degrees
            
            # Left arrow head
            left_x = end_x - head_length * np.cos(waypoint_theta - head_angle)
            left_y = end_y - head_length * np.sin(waypoint_theta - head_angle)
            pygame.draw.line(surface, (255, 0, 0), (end_x, end_y), (left_x, left_y), arrow_width)
            
            # Right arrow head
            right_x = end_x - head_length * np.cos(waypoint_theta + head_angle)
            right_y = end_y - head_length * np.sin(waypoint_theta + head_angle)
            pygame.draw.line(surface, (255, 0, 0), (end_x, end_y), (right_x, right_y), arrow_width)
            
            # Draw waypoint center dot
            pygame.draw.circle(surface, (255, 0, 0), (waypoint_px_x, waypoint_px_y), 2)
        
        # Draw candidate point if provided
        if candidate_point is not None:
            surface = self.plot_candidate_point(surface, candidate_point, res, m2pixel)
        
        return surface

    def plot_candidate_point(self, surface, candidate_point, res=(320, 500), m2pixel=100, color=(255, 255, 0), size=5):
        """
        Plot a candidate point being considered by find_waypoints_for_target_aruco_visibility.
        
        Args:
            surface: pygame surface to draw on
            candidate_point: [x, y, theta] in world coordinates
            res: resolution tuple (width, height)
            m2pixel: meters to pixel conversion factor
            color: RGB color tuple for the point
            size: radius of the point in pixels
        """
        if candidate_point is None or len(candidate_point) < 3:
            return surface
            
        # Convert world coordinates to relative coordinates (relative to robot)
        robot_xy = self.robot.state[:2, 0].reshape((2, 1))
        relative_point = np.array(candidate_point[:2]).reshape((2, 1)) - robot_xy
        
        # Convert to image coordinates
        point_xy = (relative_point[0, 0], relative_point[1, 0])
        point_px = self.to_im_coor(point_xy, res, m2pixel)
        
        # Draw the candidate point
        pygame.draw.circle(surface, color, point_px, size)
        
        # Draw a small arrow to show orientation
        if len(candidate_point) >= 3:
            theta = candidate_point[2]
            arrow_length = 10
            end_x = point_px[0] + arrow_length * np.cos(theta)
            end_y = point_px[1] + arrow_length * np.sin(theta)
            pygame.draw.line(surface, color, point_px, (int(end_x), int(end_y)), 2)
        
        return surface

    @staticmethod
    def rot_center(image, angle):
        """rotate an image while keeping its center and size"""
        orig_rect = image.get_rect()
        rot_image = pygame.transform.rotate(image, angle)
        rot_rect = orig_rect.copy()
        rot_rect.center = rot_image.get_rect().center
        rot_image = rot_image.subsurface(rot_rect).copy()
        return rot_image       

    @staticmethod
    def make_ellipse(P):
        try:
            e_vals, e_vecs = np.linalg.eig(P)
            idx = e_vals.argsort()[::-1]   
            e_vals = e_vals[idx]
            e_vecs = e_vecs[:, idx]
            alpha = np.sqrt(4.605)
            axes_len = e_vals*2*alpha
            if abs(e_vecs[1, 0]) > 1e-3:
                angle = np.arctan(e_vecs[0, 0]/e_vecs[1, 0])
            else:
                angle = 0
            return (axes_len[0], axes_len[1]), angle
        except:
            return (0, 0), 0