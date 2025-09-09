#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SLAM & Target Pose Accuracy Visualizer (single file)

- Reuses your parsing & metrics.
- Plots:
  1) ArUco markers (GT vs. estimates), raw & aligned, with residual arrows.
  2) Per-target (object) errors bar chart (after alignment when available).
  3) (Optional if data exists) Object positions overlay by type (GT vs. aligned estimates).

Usage examples:
  python visualize_accuracy.py --true-map true_map.txt --slam-est lab_output/slam.txt --target-est lab_output/targets.txt
  python visualize_accuracy.py --slam-only --save-prefix run1 --no-show
  python visualize_accuracy.py --target-only
"""

import json
import argparse
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt


# list of target fruit and veg types (kept for reference)
TARGET_TYPES = ['orange', 'lemon', 'pear', 'tomato', 'capsicum', 'potato', 'pumpkin', 'garlic']


# =========================
# Loaders
# =========================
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
            object_type = key.split('_')[0]
            if object_type not in target_dict:
                target_dict[object_type] = np.array([[gt_dict[key]['x'], gt_dict[key]['y']]])
            else:
                target_dict[object_type] = np.append(
                    target_dict[object_type],
                    [[gt_dict[key]['x'], gt_dict[key]['y']]],
                    axis=0
                )
    return aruco_dict, target_dict


def parse_slam_map(fname: str) -> dict:
    with open(fname, 'r') as fd:
        usr_dict = json.load(fd)
    aruco_dict = {}
    for (i, tag) in enumerate(usr_dict['taglist']):
        aruco_dict[tag] = np.reshape([usr_dict['map'][0][i], usr_dict['map'][1][i]], (2, 1))
    return aruco_dict


def parse_object_map(fname):
    with open(fname, 'r') as fd:
        usr_dict = json.load(fd)
    target_dict = {}

    for key in usr_dict:
        object_type = key.split('_')[0]
        if object_type not in target_dict:
            target_dict[object_type] = np.array([[usr_dict[key]['x'], usr_dict[key]['y']]])
        else:
            target_dict[object_type] = np.append(
                target_dict[object_type],
                [[usr_dict[key]['x'], usr_dict[key]['y']]],
                axis=0
            )
    return target_dict


# =========================
# SLAM helpers
# =========================
def match_aruco_points(aruco0: dict, aruco1: dict):
    points0 = []
    points1 = []
    keys = []
    for key in aruco0:
        if key not in aruco1:
            continue
        points0.append(aruco0[key])
        points1.append(aruco1[key])
        keys.append(key)
    if len(points0) == 0:
        return [], np.zeros((2, 0)), np.zeros((2, 0))
    return keys, np.hstack(points0), np.hstack(points1)


def solve_umeyama2d(points1, points2):
    # Solve the optimal transform such that R(theta) * p1_i + t = p2_i
    assert (points1.shape[0] == 2)
    assert (points1.shape[0] == points2.shape[0])
    assert (points1.shape[1] == points2.shape[1])

    num_points = points1.shape[1]
    mu1 = 1 / num_points * np.reshape(np.sum(points1, axis=1), (2, -1))
    mu2 = 1 / num_points * np.reshape(np.sum(points2, axis=1), (2, -1))
    # variances not strictly needed for pure R,t here
    Sig12 = 1 / num_points * (points2 - mu2) @ (points1 - mu1).T

    U, d, Vh = np.linalg.svd(Sig12)
    S = np.eye(2)
    if np.linalg.det(Sig12) < 0:
        S[-1, -1] = -1

    R = U @ S @ Vh
    theta = np.arctan2(R[1, 0], R[0, 0])
    x = mu2 - R @ mu1
    return theta, x


def apply_transform(theta, x, points):
    # Apply an SE(2) transform to a set of 2D points
    assert (points.shape[0] == 2)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array(((c, -s), (s, c)))
    points_transformed = R @ points + x
    return points_transformed


def compute_slam_rmse(points1, points2):
    # Compute the RMSE between two matched sets of 2D points.
    assert(points1.shape[0] == 2)
    assert(points1.shape[0] == points2.shape[0])
    assert(points1.shape[1] == points2.shape[1])
    num_points = points1.shape[1]
    residual = (points1 - points2)
    # Finding highest rmse for unknown markers (kept as in your original code)
    if num_points != 10:
        highest_residual = 0
        highest_residual_index = 0
        for i in range(num_points):
            val = residual[0][i]**2 + residual[1][i]**2
            if val > highest_residual:
                highest_residual = val
                highest_residual_index = i
        highest_residual_array = [[residual[0][highest_residual_index]], [residual[1][highest_residual_index]]]
        for _ in range(10 - num_points):
            residual = np.concatenate((residual, highest_residual_array), axis=1)

    unraveled_residual = residual
    residual_flat = residual.ravel()
    MSE = 1.0 / 10 * np.sum(residual_flat**2)
    return np.sqrt(MSE), unraveled_residual


# =========================
# Object/targets helpers
# =========================
def compute_object_est_error(gt_list, est_list):
    """Compute per-object Euclidean error with your original rules."""
    MAX_ERROR = 0.5
    object_errors = {}

    for target_type in gt_list:
        n_gt = len(gt_list[target_type])  # number of targets in this fruit type
        type_errors = []
        for i, gt in enumerate(gt_list[target_type]):
            dist = []
            try:
                for est in est_list[target_type]:
                    dist.append(np.linalg.norm(gt - est))  # Euclidean distance
                n_est = len(est_list[target_type])
                # if this fruit type has been detected
                if len(dist) > 0:
                    if n_est > n_gt:    # more estimation than target, take the mean error
                        object_errors[f'{target_type}_{i}'] = np.round(np.mean(dist), 3)
                    elif n_est < n_gt:  # fewer estimates than targets
                        type_errors.append(np.min(dist))
                    else:               # normal case: n_est == n_gt
                        object_errors[f'{target_type}_{i}'] = np.round(np.min(dist), 3)
            except Exception:
                # no estimation for this type
                for j in range(n_gt):
                    object_errors[f'{target_type}_{j}'] = MAX_ERROR

        if len(type_errors) > 0:    # n_est < n_gt scenario
            type_errors = np.sort(type_errors)
            for i in range(len(type_errors) - 1):
                object_errors[f'{target_type}_{i+1}'] = np.round(type_errors[i], 3)
            object_errors[f'{target_type}_{0}'] = MAX_ERROR

    return object_errors


def align_object_poses(theta, x, objects_est):
    """Align object poses dict using the same SE(2) transform from SLAM."""
    objects = deepcopy(objects_est)
    aligned = {}
    c, s = np.cos(theta), np.sin(theta)
    R = np.array(((c, -s), (s, c)))

    for obj_type, poses in objects.items():
        poses = np.asarray(poses)  # (N,2)
        if poses.size == 0:
            aligned[obj_type] = poses
            continue
        pts = poses.T  # (2,N)
        pts_al = R @ pts + x  # (2,N)
        aligned[obj_type] = pts_al.T  # back to (N,2)
    return aligned


# =========================
# Visualization
# =========================
def visualize_accuracy(
    true_map: str = 'true_map.txt',
    slam_est: str = 'lab_output/slam.txt',
    target_est: str = 'lab_output/targets.txt',
    slam_only: bool = False,
    target_only: bool = False,
    save_prefix: str | None = None,
    show: bool = True
):
    if slam_only and target_only:
        raise ValueError("You cannot choose slam_only and target_only at the same time!")

    # ---- Load GT
    aruco_gt, objects_gt = parse_true_map(true_map)

    theta = None
    x = None

    # =========================
    # 1) SLAM markers (ArUco)
    # =========================
    if not target_only:
        aruco_est = parse_slam_map(slam_est)
        taglist, slam_est_vec, slam_gt_vec = match_aruco_points(aruco_est, aruco_gt)

        if slam_est_vec.size == 0:
            print("No overlapping ArUco IDs between GT and Est. Skipping SLAM plot.")
        else:
            theta, x = solve_umeyama2d(slam_est_vec, slam_gt_vec)
            slam_est_vec_aligned = apply_transform(theta, x, slam_est_vec)

            rmse_before, _ = compute_slam_rmse(slam_est_vec, slam_gt_vec)
            rmse_after, res = compute_slam_rmse(slam_est_vec_aligned, slam_gt_vec)

            plt.figure()
            # Ground truth markers
            plt.scatter(slam_gt_vec[0, :], slam_gt_vec[1, :], marker='o', label='GT markers')

            # Estimates before alignment
            plt.scatter(slam_est_vec[0, :], slam_est_vec[1, :], marker='x', label='Est (raw)')

            # Estimates after alignment
            plt.scatter(slam_est_vec_aligned[0, :], slam_est_vec_aligned[1, :], marker='^', label='Est (aligned)')

            # Residual arrows (aligned -> GT)
            dx = slam_gt_vec[0, :] - slam_est_vec_aligned[0, :]
            dy = slam_gt_vec[1, :] - slam_est_vec_aligned[1, :]
            plt.quiver(
                slam_est_vec_aligned[0, :], slam_est_vec_aligned[1, :],
                dx, dy, angles='xy', scale_units='xy', scale=1,
                width=0.003, alpha=0.8, label='Residuals (aligned → GT)'
            )

            # Tag labels near GT points for clarity
            for i, t in enumerate(taglist):
                plt.text(slam_gt_vec[0, i], slam_gt_vec[1, i], f' {t}', fontsize=8)

            plt.gca().set_aspect('equal', adjustable='box')
            plt.grid(True, linestyle=':')
            plt.xlabel('X (m)')
            plt.ylabel('Y (m)')
            plt.title(f'SLAM markers — RMSE raw={rmse_before:.3f} m, aligned={rmse_after:.3f} m')
            plt.legend(loc='best')

            if save_prefix:
                plt.savefig(f"{save_prefix}_slam.png", dpi=160, bbox_inches='tight')

    # ==================================
    # 2) Target object pose estimation
    # ==================================
    objects_est_aligned = None
    if not slam_only:
        objects_est = parse_object_map(target_est)

        # If we already estimated a transform from markers, align targets too
        if theta is not None and x is not None:
            objects_est_aligned = align_object_poses(theta, x, objects_est)
        else:
            # If we didn't have markers or couldn't align, just use raw
            objects_est_aligned = objects_est

        # Compute errors (after alignment if available)
        obj_errors = compute_object_est_error(objects_gt, objects_est_aligned)

        if len(obj_errors) == 0:
            print("No target errors computed (maybe no overlapping target types?). Skipping target plot.")
        else:
            # ---- Figure 2: Bar chart of per-target errors
            labels = sorted(obj_errors.keys())
            values = [obj_errors[k] for k in labels]

            plt.figure()
            x_idx = np.arange(len(labels))
            plt.bar(x_idx, values)
            plt.xticks(x_idx, labels, rotation=45, ha='right')
            plt.ylabel('Position error (m)')
            plt.title('Target pose estimation errors (after alignment)')
            plt.grid(True, axis='y', linestyle=':')

            # Reference lines for your scoring thresholds
            plt.axhline(0.5, linestyle='--', linewidth=1)    # MAX_ERROR
            plt.axhline(0.025, linestyle='--', linewidth=1)  # "perfect" threshold

            if save_prefix:
                plt.savefig(f"{save_prefix}_targets.png", dpi=160, bbox_inches='tight')

    # ==================================
    # 3) Object overlay (GT vs aligned est)
    # ==================================
    if (not slam_only) and (objects_est_aligned is not None) and (len(objects_gt) > 0):
        # Only plot if there is data on both sides
        has_any = any(len(v) > 0 for v in objects_est_aligned.values()) and any(len(v) > 0 for v in objects_gt.values())
        if has_any:
            plt.figure()
            # Plot GT as filled circles, Est (aligned) as crosses, per type
            for obj_type in sorted(set(list(objects_gt.keys()) + list(objects_est_aligned.keys()))):
                gt_pts = np.asarray(objects_gt.get(obj_type, np.empty((0, 2))))
                est_pts = np.asarray(objects_est_aligned.get(obj_type, np.empty((0, 2))))

                if gt_pts.size > 0:
                    plt.scatter(gt_pts[:, 0], gt_pts[:, 1], marker='o', label=f'{obj_type} GT')
                if est_pts.size > 0:
                    plt.scatter(est_pts[:, 0], est_pts[:, 1], marker='x', label=f'{obj_type} est')

            plt.gca().set_aspect('equal', adjustable='box')
            plt.grid(True, linestyle=':')
            plt.xlabel('X (m)')
            plt.ylabel('Y (m)')
            plt.title('Target positions by type — GT vs. (aligned) estimates')
            plt.legend(loc='best', ncol=2, fontsize=8)

            if save_prefix:
                plt.savefig(f"{save_prefix}_targets_overlay.png", dpi=160, bbox_inches='tight')

    if show:
        plt.show()


# =========================
# CLI
# =========================
def main():
    p = argparse.ArgumentParser(description='Visualize SLAM and Target Pose Accuracy')
    p.add_argument('--true-map', type=str, default='true_map.txt', help='Path to ground-truth JSON')
    p.add_argument('--slam-est', type=str, default='lab_output/slam.txt', help='Path to SLAM estimate JSON')
    p.add_argument('--target-est', type=str, default='lab_output/targets.txt', help='Path to target estimate JSON')
    p.add_argument('--slam-only', action='store_true', help='Only evaluate/plot SLAM')
    p.add_argument('--target-only', action='store_true', help='Only evaluate/plot targets')
    p.add_argument('--save-prefix', type=str, default=None, help='If set, saves figures with this prefix')
    p.add_argument('--no-show', action='store_true', help='Do not display windows (useful for headless runs)')
    args = p.parse_args()

    visualize_accuracy(
        true_map=args.true_map,
        slam_est=args.slam_est,
        target_est=args.target_est,
        slam_only=args.slam_only,
        target_only=args.target_only,
        save_prefix=args.save_prefix,
        show=not args.no_show
    )


if __name__ == '__main__':
    main()
