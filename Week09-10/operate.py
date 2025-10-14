# teleoperate the robot, perform SLAM and object detection

import os
import sys
import time
import cv2
import ast
import json
import numpy as np
from collections import namedtuple
from util.measure import Marker
# import utility functions
sys.path.insert(0, "{}/util".format(os.getcwd()))
from util.pibot import PenguinPi    # access the robot
import util.DatasetHandler as dh    # save/load functions
import util.measure as measure      # measurements
import pygame                       # python package for GUI
import shutil                       # python package for file operations

# import SLAM components you developed in M2
sys.path.insert(0, "{}/slam".format(os.getcwd()))
from slam.ekf import EKF
from slam.robot import Robot
import slam.aruco_detector as aruco
from TargetPoseEst import TargetPoseEst, camera_matrix, yolo
# import YOLO components 
from YOLO.detector import Detector
pygame.font.init()
TITLE_FONT = pygame.font.Font('pics/8-BitMadness.ttf', 35)
TEXT_FONT = pygame.font.Font('pics/8-BitMadness.ttf', 40)

import SLAM_eval
import mapping_eval

class Operate:
    def __init__(self, parent, args, camera_distance_from_robot_center_m, marker_length_m, aruco_cube_length_m, max_detection_distance_m):
        self.args = args
        self.folder = 'pibot_dataset/'
        self.waypoints = []
        if not os.path.exists(self.folder):
            os.makedirs(self.folder)
        else:
            shutil.rmtree(self.folder)
            os.makedirs(self.folder)

        # initialise data parameters
        if args.play_data:
            self.pibot = dh.DatasetPlayer("record")
        else:
            self.pibot = PenguinPi(args.ip, args.port)

        # initialise SLAM parameters
        self.ekf = self.init_ekf(args.calib_dir, args.ip, camera_distance_from_robot_center_m)
        self.aruco_det = aruco.aruco_detector(
            self.ekf.robot, marker_length=marker_length_m, aruco_cube_length=aruco_cube_length_m)  # size of the ARUCO markers

        if args.save_data:
            self.data = dh.DatasetWriter('record')
        else:
            self.data = None
        self.output = dh.OutputWriter('lab_output')
        self.command = {'motion': [0, 0],
                        'inference': False,
                        'output': False,
                        'save_inference': False,
                        'save_image': False,
                        'check_unsure': False}
        self.quit = False
        self.pred_fname = ''
        self.request_recover_robot = False
        self.target_est = {}
        self.detected_type_list = []
        self.file_output = None
        self.ekf_on = True
        self.double_reset_comfirm = 0
        self.image_id = 0
        self.notification = 'Press ENTER to start SLAM'
        self.pred_notifier = False
        # a 5min timer
        self.count_down = 300
        self.start_time = time.time()
        self.control_clock = time.time()
        # initialise images
        self.img = np.zeros([240, 320, 3], dtype=np.uint8)
        self.aruco_img = np.zeros([240, 320, 3], dtype=np.uint8)
        self.detector_output = np.zeros([240, 320], dtype=np.uint8)
        self.target_pos_est = TargetPoseEst(self, camera_distance_from_robot_center_m, max_detection_distance_m)
        self.target_est = {}
        self.detected_type_list = []
        if args.yolo_model == "":
            self.detector = None
            self.yolo_vis = cv2.imread('pics/8bit/detector_splash.png')
        else:
            self.detector = Detector(args.yolo_model)
            self.yolo_vis = np.ones((240, 320, 3)) * 100
        self.bg = pygame.image.load('pics/gui_mask.jpg')
        self.parent = parent
        self.current_rmse = None
        self.avg_object_error = None

    # wheel control
    def control(self):
        dt = 0.2
        args = self.args
        if args.play_data:
            #lv, rv = self.pibot.set_velocity()
            lv = 0
            rv = 0
        else:
            #print(self.pibot.getVoltage())
            lv, rv = self.pibot.set_velocity(
                self.command['motion'], time=dt)
        if self.data is not None:
            self.data.write_keyboard(lv, rv)

        # running in sim
        if args.ip == 'localhost':
            drive_meas = measure.Drive(lv, rv, dt)
        # running on physical robot (right wheel reversed)
        else:
            if lv == 0 and rv == 0:
                return None
            drive_meas = measure.Drive(lv, -rv, dt)
        self.control_clock = time.time()
        return drive_meas

    # camera control
    def take_pic(self):
        self.img = self.pibot.get_image()
        if self.data is not None:
            self.data.write_image(self.img)

    def update_rmse(self):
        gt_file = "M3_prac_map_full.txt"
        us_file = "lab_output/slam.txt"

        if not os.path.exists(gt_file) or not os.path.exists(us_file):
            print("Ground truth or estimate file does not exist.")
            return
        
        gt_aruco = SLAM_eval.parse_groundtruth(gt_file)
        us_aruco = {}
        for tag, pos in zip(self.ekf.taglist, self.ekf.markers.T):
            us_aruco[tag] = np.array([pos]).reshape(2,1)
        if len(gt_aruco) == 0 or len(us_aruco) == 0:
            return
        taglist, us_vec, gt_vec = SLAM_eval.match_aruco_points(us_aruco, gt_aruco)

        if len(taglist) == 0:
            self.notification = "No matching landmarks found, RMSE not updated."
            return
        
        theta, x = SLAM_eval.solve_umeyama2d(us_vec, gt_vec)
        us_vec_aligned = SLAM_eval.apply_transform(theta, x, us_vec)

        rmse, residuals = SLAM_eval.compute_rmse(us_vec_aligned, gt_vec)
        if self.current_rmse is not None and self.current_rmse > 0.7:
            pass
        self.current_rmse = rmse

    def update_pose_est(self):        
        # save target pose estimations
        gt_file = "M3_prac_map_full.txt"
        us_file = "lab_output/targets.txt"
        us_slam_file = "lab_output/slam.txt"
        
        
        aruco_gt, objects_gt = mapping_eval.parse_true_map(gt_file)
        # evaluate SLAM
        aruco_est = {}
        for tag, pos in zip(self.ekf.taglist, self.ekf.markers.T):
            aruco_est[tag] = np.array([pos]).reshape(2,1)
        taglist, slam_est_vec, slam_gt_vec = mapping_eval.match_aruco_points(aruco_est, aruco_gt)
        theta, x = mapping_eval.solve_umeyama2d(slam_est_vec, slam_gt_vec)

        # evaluate object pose estimation errors
        objects_est = mapping_eval.parse_object_map(self.target_est)
        # align the object poses using the transform computed from SLAM
        objects_est_aligned = mapping_eval.align_object_poses(theta, x, objects_est)
        object_est_errors_aligned = mapping_eval.compute_object_est_error(objects_gt, objects_est_aligned)

        print('Object pose estimation errors after alignment:')
        print(json.dumps(object_est_errors_aligned, indent=4))

        err_lst = []
        max_error = 0.5
        min_error = 0.025
        target_est_score = 0
        target_scores = []
        for object_err in object_est_errors_aligned:
            est_err = object_est_errors_aligned[object_err]
            if est_err > max_error:
                target_score = 0
            elif est_err <= min_error:
                target_score = 1
            else:
                target_score = float((max_error-est_err)/(max_error-min_error)) 
            err_lst.append(est_err)
            target_scores.append(target_score)

        print(f'Average object pose estimation error after alignment: {np.sum(err_lst)/len(self.target_est)}')
        print(f'Individual target accuracy ratings: {target_scores}')

        self.avg_object_error = np.sum(err_lst)/len(self.target_est)

    # SLAM with ARUCO markers       
    def update_slam(self, drive_meas):
        lms, self.aruco_img = self.aruco_det.detect_marker_positions(self.img)
        for i in lms:
            if i.tag > 10:
                return
        if self.request_recover_robot:
            is_success = self.ekf.recover_from_pause(lms)
            if is_success:
                self.notification = 'Robot pose is successfuly recovered'
                self.ekf_on = True
            else:
                self.notification = 'Recover failed, need >2 landmarks!'
                self.ekf_on = False
            self.request_recover_robot = False
        elif self.ekf_on:  # and not self.debug_flag:
            self.ekf.predict(drive_meas)
            self.ekf.add_landmarks(lms)
            if len(lms) > 0:
                self.ekf.update([lms[0]])
            

        #self.target_est, self.detected_type_list = self.target_pos_est.read_img(self.img, self.ekf.robot.state, self.target_est, self.detected_type_list)
        if lms != []:
            #self.command["output"] = True
            #self.record_data()
            #self.update_rmse()
            pass

    def initialize_landmarks(self, aruco_true_pos):
        # Use aruco_true_pos to set initial landmark positions in SLAM
        
        measurements = [Marker(tag=idx+1, position=np.array(pos).reshape(2,1)) for idx, pos in enumerate(aruco_true_pos)]
        self.ekf.add_landmarks(measurements)
    # using computer vision to detect targets
    def detect_target(self):
        if self.command['inference'] and self.detector is not None:
            # need to convert the colour before passing to YOLO
            yolo_input_img = cv2.cvtColor(self.img, cv2.COLOR_RGB2BGR)

            self.detector_output, self.yolo_vis = self.detector.detect_single_image(yolo_input_img)

            # covert the colour back for display purpose
            self.yolo_vis = cv2.cvtColor(self.yolo_vis, cv2.COLOR_RGB2BGR)

            # self.command['inference'] = False     # uncomment this if you do not want to continuously predict
            self.file_output = (yolo_input_img, self.ekf)

            # self.notification = f'{len(self.detector_output)} target type(s) detected'

    # save raw images taken by the camera
    def save_image(self):
        f_ = os.path.join(self.folder, f'img_{self.image_id}.png')
        if self.command['save_image']:
            image = self.pibot.get_image()
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(f_, image)
            self.image_id += 1
            self.command['save_image'] = False
            self.notification = f'{f_} is saved'

    # wheel and camera calibration for SLAM
    def init_ekf(self, datadir, ip, camera_distance_from_robot_center_m):
        fileK = "{}intrinsic.txt".format(datadir)
        camera_matrix = np.loadtxt(fileK, delimiter=',')
        fileD = "{}distCoeffs.txt".format(datadir)
        dist_coeffs = np.loadtxt(fileD, delimiter=',')
        fileS = "{}scale.txt".format(datadir)
        scale = np.loadtxt(fileS, delimiter=',')
        if ip == 'localhost':
            scale /= 2
        fileB = "{}baseline.txt".format(datadir)
        baseline = np.loadtxt(fileB, delimiter=',')
        robot = Robot(baseline, scale, camera_matrix, dist_coeffs)
        return EKF(self, robot, camera_distance_from_robot_center_m)

    # save SLAM map
    def record_data(self):
        if self.command['output']:
            self.parent.save_map_data(slam=True, targets=True)
            self.notification = 'Map is saved'
            self.command['output'] = False
        # save inference with the matching robot pose and detector labels
        if self.command['save_inference']:
            if self.file_output is not None:
                # image = cv2.cvtColor(self.file_output[0], cv2.COLOR_RGB2BGR)
                self.pred_fname = self.output.write_image(self.file_output[0],
                                                          self.file_output[1])
                self.notification = f'Prediction is saved to {operate.pred_fname}'
            else:
                self.notification = f'No prediction in buffer, save ignored'

            #self.update_()
            self.command['save_inference'] = False

    # paint the GUI            
    def draw(self):
        canvas = self.parent.canvas
        fruit_list = self.target_est.keys()
        fruit_true_pos = list(self.target_est.values())
        for i in range(len(fruit_true_pos)):
            fruit_true_pos[i] = np.array([fruit_true_pos[i]["x"], fruit_true_pos[i]["y"]])
        path = self.parent.current_path
        if type(path) == str:
            path = np.array([])
        canvas.blit(self.bg, (0, 0))
        text_colour = (220, 220, 220)
        v_pad = 40
        h_pad = 20

        # paint SLAM outputs
        waypoint = None
        if hasattr(self.parent, 'current_target') and self.parent.current_target is not None:
            waypoint = self.parent.current_target
        
        # Get candidate point if available
        candidate_point = None
        if hasattr(self.parent, 'current_candidate_point') and self.parent.current_candidate_point is not None:
            candidate_point = self.parent.current_candidate_point
            
        ekf_view = self.ekf.draw_slam_state(res=(320, 480 + v_pad),
                                            not_pause=self.ekf_on, fruit_list=fruit_list, fruit_true_pos=fruit_true_pos, path=path, waypoint=waypoint, candidate_point=candidate_point)
        canvas.blit(ekf_view, (2 * h_pad + 320, v_pad))

        robot_view = cv2.resize(self.aruco_img, (320, 240))
        self.draw_pygame_window(canvas, robot_view,
                                position=(h_pad, v_pad)
                                )

        # for target detector (M3)
        detector_view = cv2.resize(self.yolo_vis, (320, 240), cv2.INTER_NEAREST)
        self.draw_pygame_window(canvas, detector_view,
                                position=(h_pad, 240 + 2 * v_pad)
                                )

        # canvas.blit(self.gui_mask, (0, 0))
        self.put_caption(canvas, caption='SLAM', position=(2 * h_pad + 320, v_pad))
        self.put_caption(canvas, caption='Detector',
                         position=(h_pad, 240 + 2 * v_pad))
        self.put_caption(canvas, caption='PiBot Cam', position=(h_pad, v_pad))

        notifiation = TEXT_FONT.render(self.notification,
                                       False, text_colour)
        canvas.blit(notifiation, (h_pad + 10, 596))

        time_remain = self.count_down - time.time() + self.start_time
        if time_remain > 0:
            time_remain = f'Count Down: {time_remain:03.0f}s'
        elif int(time_remain) % 2 == 0:
            time_remain = "Time Is Up !!!"
        else:
            time_remain = ""
        count_down_surface = TEXT_FONT.render(time_remain, False, (50, 50, 50))
        canvas.blit(count_down_surface, (2 * h_pad + 320 + 5, 530))

        if self.current_rmse is not None:
            rmse_text = f'RMSE: {self.current_rmse:.3f}'
        else:
            rmse_text = 'RMSE: N/A'
        rmse_surface = TEXT_FONT.render(rmse_text, False, (50, 50, 50))
        canvas.blit(rmse_surface, (2 * h_pad + 320 + 5, 500))

        if self.avg_object_error is not None:
            obj_error_text = f'Av. obj error: {self.avg_object_error:.3f}'
        else:
            obj_error_text = 'Av. obj error: N/A'
        obj_error_surface = TEXT_FONT.render(obj_error_text, False, (50, 50, 50))
        canvas.blit(obj_error_surface, (2 * h_pad + 320 + 5, 470))


        return canvas

    def to_canvas_coordinates(self, pos):
        # Example transformation: scale and translate the position
        scale = 100  # Example scale factor
        offset_x, offset_y = 520, 300  # Example offsets
        x = int(-pos[0] * scale + offset_x)
        y = int(pos[1] * scale + offset_y)
        return x, y
    @staticmethod
    def draw_pygame_window(canvas, cv2_img, position):
        cv2_img = np.rot90(cv2_img)
        view = pygame.surfarray.make_surface(cv2_img)
        view = pygame.transform.flip(view, True, False)
        canvas.blit(view, position)

    @staticmethod
    def put_caption(canvas, caption, position, text_colour=(200, 200, 200)):
        caption_surface = TITLE_FONT.render(caption,
                                            False, text_colour)
        canvas.blit(caption_surface, (position[0], position[1] - 25))

    # keyboard teleoperation, replace with your M1 codes if preferred        
    def update_keyboard(self):
        motion_key_pressed = False
        for event in pygame.event.get():
            # drive forward
            if event.type == pygame.KEYDOWN and event.key == pygame.K_UP:
                 self.command["motion"] = [1,0]
                 motion_key_pressed = True
                 print("motion key pressed")
                 #self.pibot.set_velocity(self.command["motion"])
            # drive backward
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_DOWN:
                self.command["motion"] = [-1, 0]
                motion_key_pressed = True
                print("motion key pressed")
                #self.pibot.set_velocity(self.command["motion"])
                
            # turn left
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_LEFT:
                self.command["motion"] = [0, 1]
                motion_key_pressed = True
                print("motion key pressed")
                #self.pibot.set_velocity(self.command["motion"])
                
            # drive right
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_RIGHT:
                self.command["motion"] = [0, -1]
                motion_key_pressed = True
                print("motion key pressed")
                #self.pibot.set_velocity(self.command["motion"])
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                self.command['motion'] = [0, 0]
            # save image
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_i:
                self.command['save_image'] = True
            # save SLAM map
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_s:
                self.command['output'] = True
            # reset SLAM map
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                if self.double_reset_comfirm == 0:
                    self.notification = 'Press again to confirm CLEAR MAP'
                    self.double_reset_comfirm += 1
                elif self.double_reset_comfirm == 1:
                    self.notification = 'SLAM Map is cleared'
                    self.double_reset_comfirm = 0
                    self.ekf.reset()
            # run SLAM
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
                n_observed_markers = len(self.ekf.taglist)
                if n_observed_markers == 0:
                    if not self.ekf_on:
                        self.notification = 'SLAM is running'
                        self.ekf_on = True
                    else:
                        self.notification = '> 2 landmarks is required for pausing'
                else:
                    if not self.ekf_on:
                        self.request_recover_robot = True
                    self.ekf_on = not self.ekf_on
                    if self.ekf_on:
                        self.notification = 'SLAM is running'
                    else:
                        self.notification = 'SLAM is paused'
            # run object detector
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                self.command['inference'] = True
            # save object detection outputs
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_n:
                self.command['save_inference'] = True
            # check unsure targets
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_l:
                self.command['check_unsure'] = True
            # toggle pose estimation
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_u:
                self.parent.pos_on = not self.parent.pos_on
            # quit
            elif event.type == pygame.QUIT:
                self.quit = True
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.quit = True
            elif event.type == pygame.MOUSEBUTTONDOWN:
                # Get mouse position
                mouse_x, mouse_y = pygame.mouse.get_pos()
                # Convert pixel to map coordinates (example scaling, adjust as needed)
                map_x = -(mouse_x - 520) / 100.0  # Example: center at 340, scale 100 px/m
                map_y = (mouse_y - 300) / 100.0  # Example: invert y, offset 40 
                robot_x, robot_y, robot_theta = self.ekf.robot.state.flatten()
                # Convert to global map coordinates
                waypoint = np.array([robot_x + map_x, robot_y + map_y, 0.0])
                self.waypoints.append(waypoint)
                return waypoint
            elif event.type == pygame.KEYUP and (event.key == pygame.K_UP or event.key == pygame.K_DOWN or event.key == pygame.K_LEFT or event.key == pygame.K_RIGHT):
                self.command['motion'] = [0, 0]
                print("motion key released")

        if self.quit:
            pygame.quit()
            sys.exit()


    def update_functions(self, drive_meas):
        self.update_keyboard()
        if drive_meas is None:
            drive_meas = self.control()
            if drive_meas is None:
                drive_meas = measure.Drive(0, 0, 0)
        self.take_pic()
        self.update_slam(drive_meas)
        if self.parent.pos_on:
            self.target_est, self.detected_type_list = self.target_pos_est.read_img(self.img, self.ekf.robot.state, self.target_est, self.detected_type_list)
        self.record_data()
        self.save_image()
        self.parent.path_generator.dump_all_matrices()
        #self.detect_target()
        
        # Handle check_unsure command
        if self.command['check_unsure']:
            self.parent.check_the_unsure()
            self.command['check_unsure'] = False
        self.draw()
        pygame.display.update()

    def vision():
        aruco_present = getattr(self, "visible_markers", None)
        if aruco_present is None:
            aruco_present = getattr(self, "aruco_dets", [])
        have_aruco = aruco_present is not None and len(aruco_present) > 0

        have_fruit = self.detected_type_list is not None and len(self.detected_type_list) > 0

        if have_aruco and have_fruit:
            # store a copy so later modifications to self.img don’t affect saved frames
            self.frames_with_both.append(self.img.copy())

            if hasattr(self, "frames_with_both"):
                self.frames_with_both.append({
                    "aruco": list(aruco_present) if isinstance(aruco_present, (list, tuple, set)) else aruco_present,
                    "fruits": list(self.detected_type_list)
                })

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", metavar='', type=str, default='192.168.50.1')
    parser.add_argument("--port", metavar='', type=int, default=8080)
    parser.add_argument("--calib_dir", type=str, default="calibration/param/")
    parser.add_argument("--save_data", action='store_true')
    parser.add_argument("--play_data", action='store_true')
    parser.add_argument("--yolo_model", default='YOLO/model/yolov8_model.pt')
    args, _ = parser.parse_known_args()

    pygame.font.init()
    TITLE_FONT = pygame.font.Font('pics/8-BitMadness.ttf', 35)
    TEXT_FONT = pygame.font.Font('pics/8-BitMadness.ttf', 40)

    width, height = 700, 660
    canvas = pygame.display.set_mode((width, height))
    pygame.display.set_caption('ECE4078 2023 Lab')
    pygame.display.set_icon(pygame.image.load('pics/8bit/pibot5.png'))
    canvas.fill((0, 0, 0))
    splash = pygame.image.load('pics/loading.png')
    pibot_animate = [pygame.image.load('pics/8bit/pibot1.png'),
                     pygame.image.load('pics/8bit/pibot2.png'),
                     pygame.image.load('pics/8bit/pibot3.png'),
                     pygame.image.load('pics/8bit/pibot4.png'),
                     pygame.image.load('pics/8bit/pibot5.png')]
    pygame.display.update()

    start = False

    counter = 40
    while not start:
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                start = True
        canvas.blit(splash, (0, 0))
        x_ = min(counter, 600)
        if x_ < 600:
            canvas.blit(pibot_animate[counter % 10 // 2], (x_, 565))
            pygame.display.update()
            counter += 2

    operate = Operate(args)

    while start:
        operate.update_keyboard()
        operate.take_pic()
        drive_meas = operate.control()
        operate.update_slam(drive_meas)
        operate.record_data()
        operate.save_image()
        operate.detect_target()
        # visualise
        operate.draw(canvas, shopping_list)
        pygame.display.update()
