# Autonomous Robot Navigation — SLAM & Object Detection

**Monash University | ECE/Robotics Project | 2024**

## Overview
This project implements a fully autonomous navigation and object detection 
system on a **PenguinPi robot**, developed as part of a Monash University 
robotics unit. The robot is placed in an unknown environment populated with 
ARUCO markers and fruit objects, and must autonomously map the environment, 
localise itself, detect and classify fruits, and navigate to target fruits 
on command — all without any human intervention after deployment.

The system integrates two core pipelines: an **EKF-SLAM mapping pipeline** 
that builds a real-time map of the environment using ARUCO marker landmarks, 
and a **YOLO-based object detection pipeline** trained on a custom 
fruit/vegetable dataset captured by the team. These two pipelines are fused 
so that detected fruits are incorporated into the robot's map as navigable 
targets, enabling the robot to plan and execute paths to specific fruit 
locations based on its estimated position within the environment.

## Key Results
- 📍 35% improvement in object detection accuracy over baseline
- 📍 27% reduction in false positives after YOLO fine-tuning
- 📍 Reliable end-to-end autonomous navigation in real test environments

## Tech Stack
- **Language:** Python
- **Libraries:** NumPy, OpenCV, PyTorch
- **Detection Model:** YOLO (fine-tuned on custom dataset)
- **Localisation:** EKF-SLAM with ARUCO marker detection
- **Navigation:** Modified A* (A-Star) Mapping Algorithm (with Object Avoidance)

## How It Works
**Phase 1 — Mapping & Localisation**  
The PenguinPi drives through the unknown environment, continuously capturing 
camera frames. ARUCO markers in the environment serve as fixed landmarks. As 
each marker is detected via OpenCV, the robot's EKF (Extended Kalman Filter) 
updates its position estimate and incrementally builds a 2D map of landmark 
positions. This process accounts for accumulated odometry error, using each 
new ARUCO sighting to correct drift and maintain a reliable pose estimate 
throughout exploration.

**Phase 2 — Fruit Detection & Classification**  
Simultaneously, each camera frame is passed through a custom-trained YOLO 
model to detect and classify fruit objects (e.g. apples, lemons, oranges, 
pears, garlic). The model was trained on a dataset of fruit photographs 
captured by the team across varied lighting and distance conditions, 
achieving a 35% improvement in detection accuracy and a 27% reduction in 
false positives compared to the baseline model. Detected fruits and their 
estimated world positions are added to the map alongside ARUCO landmarks.

**Phase 3 — Autonomous Navigation**  
Once the environment is sufficiently mapped, the robot receives a target 
fruit to navigate to. Using its current EKF pose estimate and the fruit's 
mapped position, the navigation stack computes a path and drives the 
PenguinPi to within a set distance of the target — stopping and confirming 
arrival via live detection. The robot repeats this process for multiple 
target fruits sequentially, demonstrating reliable end-to-end autonomous 
behaviour across dynamic and previously unseen environments.

### Technical Challenges
- Managing EKF drift over long exploration paths in environments with sparse 
  ARUCO coverage
- Training a robust YOLO model on a small, self-collected dataset with 
  significant variation in fruit appearance, scale, and occlusion
- Fusing the coordinate frames of the SLAM map and the YOLO detections into 
  a single consistent world model
- Handling real-time processing constraints on the PenguinPi's limited 
  onboard compute

## Team
Built collaboratively as part of Monash University coursework.
Individual contributions: Robot positioning (world frame and robot frame), EKF localisation, Modified A Star Mapping Algorithm, YOLO training pipeline,
system integration.
