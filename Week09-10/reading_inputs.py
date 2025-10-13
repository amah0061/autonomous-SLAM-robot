import json
import numpy as np
from util.measure import Marker

def read_true_map(fname):
    """Read the ground truth map and output the pose of the ArUco markers and 5 target fruits&vegs to search for

    @param fname: filename of the map
    @return:
        1) list of targets, e.g. ['lemon', 'tomato', 'garlic']
        2) locations of the targets, [[x1, y1], ..... [xn, yn]]
        3) locations of ArUco markers in order, i.e. pos[9, :] = position of the aruco10_0 marker
    """
    with open(fname, 'r') as fd:
        gt_dict = json.load(fd)
        fruit_list = []
        fruit_true_pos = []
        aruco_true_pos = np.empty([10, 2])

        # remove unique id of targets of the same type
        for key in gt_dict["markers"]:
            x = gt_dict[key]['x']
            y = gt_dict[key]['y']

            if key.startswith('aruco'):
                if key.startswith('aruco10'):
                    aruco_true_pos[9][0] = x
                    aruco_true_pos[9][1] = y
                else:
                    marker_id = int(key[5]) - 1
                    aruco_true_pos[marker_id][0] = x
                    aruco_true_pos[marker_id][1] = y
            else:
                fruit_list.append(key[:-2])
                if len(fruit_true_pos) == 0:
                    fruit_true_pos = np.array([[x, y]])
                else:
                    fruit_true_pos = np.append(fruit_true_pos, [[x, y]], axis=0)

        aruco_markers = [Marker(tag=idx+1, position=np.array(pos).reshape(2,1)) for idx, pos in enumerate(aruco_true_pos)]
        return aruco_markers, fruit_list, fruit_true_pos, gt_dict


def read_split_ground_truth_maps(aruco_fname: str, target_fname: str, num_targets: int = 5):
    """
    Reads the ground truth map from two separate JSON files: one for ArUco 
    markers and one for target fruits/vegetables.

    @param aruco_fname: filename of the ArUco marker map (e.g., 'aruco_map.json')
    @param target_fname: filename of the target map (e.g., 'fruit_map.json')
    @param num_targets: The number of unique target fruits/vegs to select.
                        Defaults to 5.
    @return:
        1) list of ArUco Marker objects
        2) list of selected unique target names (str)
        3) locations of the selected targets (np.ndarray), shape (N, 2)
        4) full ArUco dictionary (dict)
        5) full target dictionary (dict)
    """
    
    # --- Helper function to safely load JSON ---
    def load_json_file(fname):
        try:
            with open(fname, 'r') as fd:
                return json.load(fd)
        except FileNotFoundError:
            print(f"Error: Map file '{fname}' not found.")
            return None
        except json.JSONDecodeError:
            print(f"Error: Could not decode JSON from '{fname}'.")
            return None

    aruco_gt_dict = load_json_file(aruco_fname)
    target_gt_dict = load_json_file(target_fname)

    # Initialize empty returns if files couldn't be loaded
    if aruco_gt_dict is None or target_gt_dict is None:
        empty_aruco_markers = []
        empty_fruit_true_pos = np.empty([0, 2])
        return empty_aruco_markers, [], empty_fruit_true_pos, {}, {}
    
    # --- 1. ArUco Marker Processing ---
    aruco_true_pos = {} # {tag_id: [x, y]}
    for key, data in aruco_gt_dict.items():
        try:
            x, y = data['x'], data['y']
            # Assume key is of the form 'arucoX_Y', e.g., 'aruco10_0' -> 10
            tag_id = int(key.lstrip('aruco').split('_')[0])
            aruco_true_pos[tag_id] = [x, y]
        except (ValueError, TypeError, KeyError):
            print(f"Warning: ArUco entry '{key}' missing data or invalid format. Skipping.")
            continue

    # Convert to a list of Marker objects, sorted by tag ID
    aruco_markers = []
    for tag_id in sorted(aruco_true_pos.keys()):
        pos = np.array(aruco_true_pos[tag_id]).reshape(2, 1)
        aruco_markers.append(Marker(tag=tag_id, position=pos))

    # --- 2. Target (Fruit/Veg) Processing ---
    fruit_data = {}  # {name: [[x1, y1], [x2, y2], ...]}
    
    for key, data in target_gt_dict.items():
        try:
            x, y = data['x'], data['y']
            # Assumes fruit/veg keys are 'name_id', e.g., 'lemon_01' -> 'lemon'
            # Extracts 'name' by removing the last '_XX' suffix
            fruit_name = key[:-3] if len(key) >= 3 and key[-3] == '_' else key
            
            if fruit_name not in fruit_data:
                fruit_data[fruit_name] = []
            fruit_data[fruit_name].append([x, y])
        except (TypeError, KeyError):
            print(f"Warning: Target entry '{key}' missing 'x' or 'y' coordinate. Skipping.")
            continue

    # --- 3. Target Selection ---
    all_target_names = list(fruit_data.keys())
    
    # Select the specified number of unique target types
    if len(all_target_names) > num_targets:
        # Randomly select a subset
        selected_target_names = random.sample(all_target_names, num_targets)
    else:
        # Use all available targets
        selected_target_names = all_target_names

    # Compile a flat list of positions for the selected targets
    fruit_list_all_instances = []
    fruit_true_pos_list = []

    for name in selected_target_names:
        # Add the fruit name and position for *every instance* found
        for pos in fruit_data[name]:
            fruit_list_all_instances.append(name)
            fruit_true_pos_list.append(pos)

    # Convert to NumPy array
    fruit_true_pos = np.array(fruit_true_pos_list) if fruit_true_pos_list else np.empty([0, 2])
    
    # The list of unique names to return
    unique_target_names = selected_target_names
    
    # Updated return values to include both original dictionaries
    return aruco_markers, unique_target_names, fruit_true_pos, aruco_gt_dict, target_gt_dict

def read_true_map_fruit(fname):
    """Read the ground truth map and output the pose of the ArUco markers and 5 target fruits&vegs to search for

    @param fname: filename of the map
    @return:
        1) list of targets, e.g. ['lemon', 'tomato', 'garlic']
        2) locations of the targets, [[x1, y1], ..... [xn, yn]]
        3) locations of ArUco markers in order, i.e. pos[9, :] = position of the aruco10_0 marker
    """
    with open(fname, 'r') as fd:
        gt_dict = json.load(fd)
        fruit_list = []
        fruit_true_pos = []
        aruco_true_pos = np.empty([10, 2])

        # remove unique id of targets of the same type
        for key in gt_dict:
            if key.startswith('aruco'):
                continue
            x = gt_dict[key]['x']
            y = gt_dict[key]['y']

            if key.startswith('aruco'):
                pass
            else:
                fruit_list.append(key[:-2])
                if len(fruit_true_pos) == 0:
                    fruit_true_pos = np.array([[x, y]])
                else:
                    fruit_true_pos = np.append(fruit_true_pos, [[x, y]], axis=0)

        return gt_dict
    
def read_search_list(filename='search_list_test.txt'):
    """Read the search order of the target fruits

    @return: search order of the target fruits
    """
    search_list = []
    with open(filename, 'r') as fd:
        fruits = fd.readlines()

        for fruit in fruits:
            search_list.append(fruit.strip())

    return search_list

def read_fruit_dict(gt_dict):
    fruit_list = []
    fruit_true_pos = []

    # remove unique id of targets of the same type
    for key in gt_dict:
        if key.startswith('aruco'):
                continue
        x = gt_dict[key]['x']
        y = gt_dict[key]['y']
        fruit_list.append(key[:-2])
        if len(fruit_true_pos) == 0:
            fruit_true_pos = np.array([[x, y]])
        else:
            fruit_true_pos = np.append(fruit_true_pos, [[x, y]], axis=0)

    return fruit_list, fruit_true_pos


def print_target_fruits_pos(search_list, fruit_list, fruit_true_pos):
    """Print out the target fruits' pos in the search order

    @param search_list: search order of the fruits
    @param fruit_list: list of target fruits
    @param fruit_true_pos: positions of the target fruits
    """

    #print("Search order:")
    n_fruit = 1
    for fruit in search_list:
        for i in range(len(fruit_list)): # there are 5 targets amongst 10 objects
            if fruit == fruit_list[i]:
                print('{}) {} at [{}, {}]'.format(n_fruit,
                                                  fruit,
                                                  np.round(fruit_true_pos[i][0], 1),
                                                  np.round(fruit_true_pos[i][1], 1)))
        n_fruit += 1

def parse_true_map(fname):
    with open(fname, 'r') as fd:
        gt_dict = json.load(fd)
    aruco_dict = {}
    target_dict = {}

    for key in gt_dict:
        # read SLAM map
        if key.startswith('aruco'):
            aruco_num = int(key.strip('aruco')[:-2])
            aruco_dict[aruco_num] = np.reshape([gt_dict[key]['x'], gt_dict[key]['y']], (2, 1))
        # read target map
        else:
            target_dict[key] = gt_dict[key]
                
    #print(f'True marker poses: {aruco_dict}')
    #print(f'True target poses: {target_dict}')
    # return aruco_markers as a list of Marker objects with the tags being indexed at 0,
    # eg aruco_1 goes to marker 0
    aruco_markers = np.empty([10, 2])
    for key in aruco_dict:
        aruco_markers[key-1] = np.array(aruco_dict[key]).reshape(2,)
    return aruco_markers, target_dict
