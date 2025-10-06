# for computing the wheel calibration parameters
import numpy as np
import os
import sys
import cv2
sys.path.insert(0, "../util")
from pibot import PenguinPi
import json



def calibrateWheelRadius():
    # Compute the robot scale parameter using measured distance after fixed drive times.
    # For each (time, wheel velocity) run, you will input how far the robot actually traveled.

    ##########################################
    # Feel free to change the range
    ##########################################
    wheel_velocities_range = [30]
    scale_dict = {}

    # Collect drive times to test
    times = []
    print("Enter one or more drive times (seconds). Press ENTER on an empty line to finish.")
    while True:
        delta_time = input("Time [s]: ")
        if delta_time.strip() == "":
            break
        try:
            delta_time = float(delta_time)
        except ValueError:
            print("Time must be a number.")
            continue
        times.append(delta_time)

    if not times:
        print("No times entered. Exiting calibration.")
        return {}

    print("You will calibrate the robot for the following times (in seconds): {}".format(times))

    # For each time and wheel velocity, drive and record measured distance
    for delta_time in times:
        for wheel_vel in wheel_velocities_range:
            print("Driving at {} ticks/s for {:.2f} seconds.".format(wheel_vel, delta_time))
            ppi.set_velocity([1, 0], tick=wheel_vel, time=delta_time)

            while True:
                distance_str = input("Enter the distance travelled (meters): ")
                try:
                    distance = float(distance_str)
                except ValueError:
                    print("Distance must be a number.")
                    continue
                if distance < 0:
                    print("Distance must be non-negative.")
                    continue
                break

            scale = distance / (wheel_vel * delta_time) if delta_time > 0 else 0.0
            print("Computed scale: {:.6f} m/ticks (distance {:.3f} m, time {:.2f} s, wheel {} ticks/s).".format(
                scale, distance, delta_time, wheel_vel))

            # Store per measured distance for later nearest-neighbor lookup by distance
            scale_dict[distance] = scale

    return scale_dict

def get_angles(marker_length, camera_matrix, distortion_params, img):
    aruco_params = cv2.aruco.DetectorParameters()
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    marker_length = marker_length
    camera_matrix = camera_matrix
    distortion_params = distortion_params
    img = img
    corners, _, _ = cv2.aruco.detectMarkers(img, aruco_dict, parameters=aruco_params) #-y,z,x
    rvecs, _, _ = cv2.aruco.estimatePoseSingleMarkers(corners, marker_length, camera_matrix, distortion_params)

    return rvecs


def calibrateBaseline(scale):
    # Compute the robot baseline using measured rotation (degrees) after fixed spin times.
    # For each (time, wheel velocity) run, you will input how far the robot actually rotated (deg).

    ##########################################
    # Feel free to change the range / step
    ##########################################
    wheel_velocities_range = [30]
    baseline_dict = {}

    # Accept scale as dict or scalar
    if isinstance(scale, dict):
        try:
            scale_val = float(np.mean(list(scale.values())))
        except Exception:
            scale_val = 1.0
    else:
        scale_val = float(scale)
    print(scale)
    print(scale_val)
    # Collect rotation times to test
    times = []
    print("Enter one or more rotation times (seconds). Press ENTER on an empty line to finish.")
    while True:
        delta_time = input("Time [s]: ")
        if delta_time.strip() == "":
            break
        try:
            delta_time = float(delta_time)
        except ValueError:
            print("Time must be a number.")
            continue
        times.append(delta_time)

    if not times:
        print("No times entered. Exiting baseline calibration.")
        return {}

    print("You will calibrate the robot baseline for the following times (in seconds): {}".format(times))

    for delta_time in times:
        for wheel_vel in wheel_velocities_range:
            rvecs_start = get_angles(..., ..., ..., ...) # NEED TO FILL THIS IN
            print("Turning at {} ticks/s for {:.2f} seconds.".format(wheel_vel, delta_time))
            # Spin the robot at the given speed for the given time
            ppi.set_velocity([0, 1], tick=20, turning_tick=wheel_vel, time=delta_time)

            # Ask user how much the robot actually rotated
            while True:
                rvecs_end = get_angles(..., ..., ..., ...) # NEED TO FILL THIS IN
                angle_deg_start = float(rvecs_start[...]) # EDIT FOR WHICHEVER ANGLE IS NEEDED
                angle_deg_end = float(rvecs_end[...]) # EDIT FOR WHICHEVER ANGLE IS NEEDED

                if (abs(angle_deg_start - angle_deg_end) <= ...):
                    print("Good turn, calculating baseline...")
                    break
                else:
                    print("Did not turn enough, retrying...")
                

            # baseline = (2 * scale * wheel_vel * time) / radians(angle)
            baseline_val = (2.0 * scale_val * wheel_vel * delta_time) / max(1e-9, np.radians(angle_deg))
            print("Computed baseline: {:.6f} m (angle {:.2f} deg, time {:.2f} s, wheel {} ticks/s).".format(
                baseline_val, angle_deg, delta_time, wheel_vel))

            baseline_dict[angle_deg] = baseline_val

    return baseline_dict


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", metavar='', type=str, default='192.168.50.1')
    parser.add_argument("--port", metavar='', type=int, default=8080)
    args, _ = parser.parse_known_args()

    ppi = PenguinPi(args.ip,args.port)
    print(ppi.getVoltage())

    # calibrate pibot scale and baseline
    dataDir = "{}/param/".format(os.getcwd())

    print('Calibrating PiBot scale...\n')
    scale = calibrateWheelRadius()
    fileNameS = f"{dataDir}scale.json"
    with open(fileNameS, 'w') as f:
        json.dump(scale, f, indent=4)
    input("Press Enter to continue...")
    scale = json.load(open(fileNameS))
    print('Calibrating PiBot baseline...\n')
    baseline = calibrateBaseline(scale)
    fileNameB = f"{dataDir}baseline.json"
    with open(fileNameB, 'w') as g:
        json.dump(baseline, g, indent=4)

    print('Finished calibration')
