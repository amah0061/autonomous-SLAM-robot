# for computing the wheel calibration parameters
import numpy as np
import os
import sys
import cv2
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from util.pibot import PenguinPi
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

def get_angles(camera_matrix, distortion_params, img):
    """
    Detects an ArUco marker and returns the yaw (rotation about Z) angle in degrees.
    """
    aruco_params = cv2.aruco.DetectorParameters()
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    marker_length = 0.07
    corners, ids, _ = cv2.aruco.detectMarkers(img, aruco_dict, parameters=aruco_params)

    if ids is None or len(corners) == 0:
        print("No markers detected.")
        return None

    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, marker_length, camera_matrix, distortion_params)

    # Convert Rodrigues vector to rotation matrix, then extract yaw (Z rotation)
    R, _ = cv2.Rodrigues(rvecs[0])
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))  # rotation around Z-axis in degrees

    return yaw

def calibrateBaseline(scale):
    """
    Calibrate baseline. Expects `scale` (number) or dict of scales (will take first).
    Uses yaw reconstrution to handle full rotations (360°, 720°, ...).
    """
    wheel_velocity = 20
    baseline_dict = {}

    avg_scale = sum(scale.values()) / len(scale)

    pibot = PenguinPi(args.ip, args.port)

    # get angles to test
    angles = []
    while True:
        angle = input("Input the angle to rotate (in degrees): ")
        try:
            angle = int(angle)
        except ValueError:
            print("Angle must be a number.")
            continue
        angles.append(angle)
        uInput = input("Do you want to add another angle? [y/n]: ")
        if uInput.lower() != 'y':
            break

    print("You will rotate the following angles (in degrees): {}".format(angles))

    camera_matrix = np.loadtxt("param/intrinsic.txt", delimiter=',')
    distortion_params = np.loadtxt("param/distCoeffs.txt", delimiter=',')

    for angle in angles:
        print(f"\nTurning at {wheel_velocity} ticks/s for target {angle}° rotation.")

        # Repeat until measured rotation is close enough to target
        while True:
            img = pibot.get_image()
            if img is None:
                print("Warning: failed to capture image (start). Retrying...")
                continue
            start_yaw = get_angles(camera_matrix, distortion_params, img)
            if start_yaw is None:
                print("No marker at start. Retrying...")
                continue
            print(f"Start yaw: {start_yaw:.2f}°")

            delta_time = input("Input the time to rotate in seconds: ")
            try:
                delta_time = float(delta_time)
            except ValueError:
                print("Time must be a number.")
                continue

            # perform rotation
            pibot.set_velocity([0, 1], tick=20, turning_tick=wheel_velocity, time=delta_time)

            img = pibot.get_image()
            if img is None:
                print("Warning: failed to capture image (end). Retrying...")
                continue
            end_yaw = get_angles(camera_matrix, distortion_params, img)
            if end_yaw is None:
                print("No marker at end. Retrying...")
                continue
            print(f"End yaw: {end_yaw:.2f}°")

            if abs(start_yaw - end_yaw) <= 1:
                print(f"Recorded: {angle}° in {delta_time:.2f}s at {wheel_velocity} ticks/s (measured {(abs(start_yaw - end_yaw)):.2f}°).")
                break
            else:
                print(f"Measured rotation {(abs(start_yaw - end_yaw)):.2f}° != expected {angle}°, try again...")

        # compute baseline using numeric scale
        baseline = (2 * avg_scale * wheel_velocity * delta_time) / np.radians(angle)
        print("The baseline parameter is estimated as {:.6f} m.".format(baseline))
        baseline_dict[angle] = baseline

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

    '''print('Calibrating PiBot scale...\n')
    scale = calibrateWheelRadius()'''
    fileNameS = f"{dataDir}scale.json"
    '''with open(fileNameS, 'w') as f:
        json.dump(scale, f, indent=4)'''
    #input("Press Enter to continue...")
    scale = json.load(open(fileNameS))
    print('Calibrating PiBot baseline...\n')
    baseline = calibrateBaseline(scale)
    fileNameB = f"{dataDir}baseline.json"
    with open(fileNameB, 'w') as g:
        json.dump(baseline, g, indent=4)

    print('Finished calibration')
