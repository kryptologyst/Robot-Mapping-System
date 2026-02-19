"""
SLAM Package - Modern Robot Mapping System

This package provides a comprehensive SLAM implementation with support for:
- Multiple sensor types (LiDAR, IMU, wheel odometry)
- Occupancy grid mapping
- Extended Kalman Filter (EKF) SLAM
- Real-time visualization and evaluation

Author: AI Assistant
Date: 2024
License: MIT (Research/Education Use Only)
"""

from .mapping_system import RobotMappingSystem, SensorType, SensorConfig, RobotState, OccupancyGrid
from .evaluation import SLAMEvaluator
from .visualization import SLAMVisualizer

__version__ = "1.0.0"
__all__ = [
    "RobotMappingSystem",
    "SensorType", 
    "SensorConfig",
    "RobotState",
    "OccupancyGrid",
    "SLAMEvaluator",
    "SLAMVisualizer"
]
