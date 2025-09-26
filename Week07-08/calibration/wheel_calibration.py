# for computing the wheel calibration parameters
import numpy as np
import os
import sys
sys.path.insert(0, "../util")
from pibot import PenguinPi
import json



def calibrateWheelRadius():
    # Compute the robot scale parameter using a range of wheel velocities.
    # For each wheel velocity, the robot scale parameter can be computed
    # by comparing the time and distance driven to the input wheel velocities.

    ##########################################
    # Feel free to change the range / step
    ##########################################
    wheel_velocities_range = range(20, 80, 15)
    delta_times = []
    lengths = []
    scale_dict = {}

    while True:
        length = input("Input the length to calibrate at in meters: ")
        try:
            length = float(length)
        except ValueError:
            print("Length must be a number.")
            continue

        lengths.append(length)
        uInput = input("Do you want to add another length?[y/n]")
        if uInput != 'y':
            break

    print("You will calibrate the robot for the following lengths (in meters): {}".format(lengths))

    for length in lengths:
        delta_times = []
        for wheel_vel in wheel_velocities_range:
            print("Driving at {} ticks/s.".format(wheel_vel))
            # Repeat the test until the correct time is found.
            while True:
                delta_time = input("Input the time to drive in seconds: ")
                try:
                    delta_time = float(delta_time)
                except ValueError:
                    print("Time must be a number.")
                    continue

                # Drive the robot at the given speed for the given time
                ppi.set_velocity([1, 0], tick=wheel_vel, time=delta_time)

                uInput = input(f"Did the robot travel {length} m?[y/N]")
                if uInput == 'y':
                    delta_times.append(delta_time)
                    print("Recording that the robot drove {} m in {:.2f} seconds at wheel speed {}.\n".format(length, delta_time,
                                                                                                            wheel_vel))
                    break

        # Once finished driving, compute the scale parameter by averaging
        num = len(wheel_velocities_range)
        scale = 0
        for delta_time, wheel_vel in zip(delta_times, wheel_velocities_range):
            scale += (length / (wheel_vel * delta_time)) / num 
        print("The scale parameter for a length of {} m is estimated as {:.6f} m/ticks.".format(length, scale))

        scale_dict[length] = scale

    return scale_dict


def calibrateBaseline(scale):
    # Compute the robot basline parameter using a range of wheel velocities.
    # For each wheel velocity, the robot baseline parameter can be computed by
    # comparing the time elapsed and rotation completed to the input wheel
    # velocities to find out the distance between the wheels.

    ##########################################
    # Feel free to change the range / step
    ##########################################
    wheel_velocities_range = range(30, 60, 10)
    delta_times = []
    angles = []
    baseline_dict = {}

    while True:
        angle = input("Input the angle to rotate (in degrees): ")
        try:
            angle = int(angle)
        except ValueError:
            print("Angle must be a number.")
            continue

        angles.append(angle)
        uInput = input("Do you want to add another angle?[y/n]")
        if uInput != 'y':
            break

    print("You will rotate the following angles (in degrees): {}".format(angles))

    for angle in angles:
        delta_times = []
        for wheel_vel in wheel_velocities_range:
            print("Turning at {} ticks/s.".format(wheel_vel))
            # Repeat the test until the correct time is found.
            while True:
                delta_time = input("Input the time to rotate in seconds: ")
                try:
                    delta_time = float(delta_time)
                except ValueError:
                    print("Time must be a number.")
                    continue

                # Spin the robot at the given speed for the given time
                ppi.set_velocity([0, 1], tick=20,turning_tick=wheel_vel, time = delta_time)

                uInput = input(f"Did the robot spin {angle} deg?[y/N]")
                if uInput == 'y':
                    delta_times.append(delta_time)
                    print("Recording that the robot spun {} deg in {:.2f} seconds at wheel speed {}.\n".format(angle, delta_time,
                                                                                                            wheel_vel))
                    break

        # Once finished driving, compute the basline parameter by averaging
        num = len(wheel_velocities_range)
        baseline = 0
        for delta_time, wheel_vel in zip(delta_times, wheel_velocities_range):
            baseline += ((2 * scale * wheel_vel * delta_time) / (np.radians(angle)) / num)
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

    # calibrate pibot scale and baseline
    dataDir = "{}/param/".format(os.getcwd())

    print('Calibrating PiBot scale...\n')
    scale = calibrateWheelRadius()
    fileNameS = f"{dataDir}scale.json"
    with open(fileNameS, 'w') as f:
        json.dump(scale, f, indent=4)

    print('Calibrating PiBot baseline...\n')
    baseline = calibrateBaseline(scale)
    fileNameB = f"{dataDir}baseline.json"
    with open(fileNameB, 'w') as g:
        json.dump(baseline, g, indent=4)

    print('Finished calibration')
