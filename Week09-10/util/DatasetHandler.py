# save/load keyboard control sequences, images, and SLAM maps

import numpy as np
import cv2
import time as time2
import csv
import os
import json
import logging
from util.measure import Marker
# save a keyboard control sequence and a list of images seen by the robot
class DatasetWriter:
    def __init__(self, dataset_name):
        return
        self.folder = dataset_name+'/'
        
        if not os.path.exists(self.folder):
            os.makedirs(self.folder)
        else:
            os.rmdir(self.folder)
            os.makedirs(self.folder)

        kb_fname = self.folder + "keyboard.csv"    
        self.kb_f = open(kb_fname, 'w')
        self.kb_fc = csv.writer(self.kb_f)
        
        img_fname = self.folder + "images.csv"
        self.img_f = open(img_fname, 'w')
        self.img_fc = csv.writer(self.img_f)
        
        self.t0 = time2.time()
        self.image_count = 0
    
    def __del__(self):
        return
        self.kb_f.close()
        self.img_f.close()
    
    def write_keyboard(self, left_vel, right_vel):
        return
        ts = time2.time() - self.t0
        row = [ts, left_vel, right_vel]
        self.kb_fc.writerow(row)
        self.kb_f.flush()
    
    def write_image(self, image):
        return
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ts = time2.time() - self.t0
        img_fname = self.folder+str(self.image_count)+".png"
        row = [ts, self.image_count, img_fname]

        self.img_fc.writerow(row)
        self.img_f.flush()

        cv2.imwrite(img_fname, image)
        self.image_count += 1

# replay a saved keyboard control sequence and read saved images
class DatasetPlayer:
    def __init__(self, dataset_name):
        return
        #self.kb_f = open(dataset_name+"/"+"keyboard.csv", 'r')
        #self.kb_fc = csv.reader(self.kb_f)

        self.img_f = open(dataset_name+"/"+"images.csv", 'r')
        self.img_fc = csv.reader(self.img_f)

        self.t0 = time2.time()

        self.f_image = 1
        self.f_vel = 1
        
    
    def get_image(self):
        return np.zeros((1, 1, 3), dtype=np.uint8)
        try:
            row = next(self.img_fc)
            print(row)
        except StopIteration:
            if self.f_image:
                print("End of image data.")
                self.f_image = 0          
            img = np.zeros([240,320,3], dtype=np.uint8)           
            return img

        t = float(row[0])
        img = cv2.imread(row[2])
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        while time2.time() - self.t0 < t:
            continue
        return img
    
    def set_velocity(self, vel, tick=0, turning_tick=0, time=0):
        return 0, 0
        try:
            row = next(self.kb_fc)
        except StopIteration:
            if self.f_vel:
                print("End of keyboard data.")
                self.f_vel = 0
            return 0, 0

        t = float(row[0])
        while time2.time() - self.t0 < t:
            continue
        lv, rv = float(row[1]), float(row[2])
        return lv, rv

# for SLAM (M1), save the map
class OutputWriter:
    def __init__(self, folder_name="output/"):
        if not folder_name.endswith("/"):
            folder_name = folder_name + "/"
        self.folder = folder_name
        if not os.path.exists(self.folder):
            os.makedirs(self.folder)
        
        self.img_f = open(folder_name+"images.txt", 'w')   
        self.map_f = folder_name+"slam.txt"

        self.image_count = 0
        
    # def __del__(self):
    #     self.img_f.close()
    #     self.map_f.close()
    
    def get_run_number(self):
        if os.path.exists(self.folder+"runs.txt"):
            with open(self.folder+"runs.txt", 'r') as runs_f:
                run_number = int(runs_f.read().strip())
                return run_number
        else:
            return -1

    def write_map(self, slam, targets, slam_name, targets_name):
        # have a text file to track runs
        run_number = self.get_run_number()
        run_number += 1    
        with open(self.folder+"runs.txt", 'w') as runs_f:
            runs_f.write(f"{run_number}")

        map_dict = {"taglist":slam.taglist,
                    "map":slam.markers.tolist(),
                    "covariance":slam.P[3:,3:].tolist()}
        with open(self.folder+slam_name.format(run_number), 'w') as map_f:
            json.dump(map_dict, map_f, indent=2)
        if targets is not None:
            with open(self.folder+targets_name.format(run_number), 'w') as targets_f:
                json.dump(targets, targets_f, indent=2)
            
    def write_image(self, image, slam):
        img_fname = "{}pred_{}.png".format(self.folder, self.image_count)
        self.image_count += 1
        img_dict = {"pose":slam.robot.state.tolist(),
                    "imgfname":img_fname}
        img_line = json.dumps(img_dict)
        self.img_f.write(img_line+'\n')
        self.img_f.flush()
        cv2.imwrite(img_fname, image)
        return f'pred_{self.image_count}.png'

    def read_map(self, slam_name: str, targets_name: str | None = None, run_number: int | None = None):
        with open(self.folder+slam_name.format(run_number), 'r') as map_f:
            map_dict = json.load(map_f)
            taglist = map_dict["taglist"]
            markers = map_dict["map"]
            xs = markers[0]
            ys = markers[1]
            #create array with ten columns
            markers = np.zeros((10,2)) + 2.4
            for i, (xs, ys, idtag) in enumerate(zip(xs, ys, taglist)):
                markers[int(idtag-1),:] = np.array([xs, ys])
                
        with open(self.folder+targets_name.format(run_number), 'r') as targets_f:
            targets_dict = json.load(targets_f)
        return np.array(markers), targets_dict
if __name__ == '__main__':
    # For testing
    ds = DatasetWriter("test")

    for _ in range(100):
        img = np.random.randint(0,255,(240,320))
        
        ds.write_keyboard(1,2)
        ds.write_image(img)
        time.sleep(0.1)



    
