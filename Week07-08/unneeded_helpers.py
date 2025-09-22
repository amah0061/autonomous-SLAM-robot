import numpy as np
def get_waypoint():
    uInput = input("Add a new waypoint? [Y/N]")
    if uInput == 'N':
       return
    x,y = 0.0,0.0
    x = input("X coordinate of the waypoint: ")
    try:
        x = float(x)
    except ValueError:
        print("Please enter a number.")
        pass
    y = input("Y coordinate of the waypoint: ")
    try:
        y = float(y)
    except ValueError:
        print("Please enter a number.")
        pass
    
    t = input("t coordinate of the waypoint: ")
    try:
        t = float(t)
    except ValueError:
        print("Please enter a number.")
        pass
    waypoint = [x,y, t]
    return np.array(waypoint)
