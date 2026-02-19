#!/usr/bin/env python3
"""
ROS 2 SLAM Node

This node implements a ROS 2 interface for the SLAM system, providing:
- Sensor data subscription (LiDAR, IMU, odometry)
- Map publishing
- Robot state publishing
- TF2 frame management

Author: AI Assistant
Date: 2024
License: MIT (Research/Education Use Only)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

import numpy as np
from typing import Dict, Any, Optional
import logging
from pathlib import Path

# ROS 2 message types
from std_msgs.msg import Header, Float32MultiArray
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist, PoseStamped
from nav_msgs.msg import OccupancyGrid, MapMetaData, Path
from sensor_msgs.msg import LaserScan, Imu, PointCloud2
from tf2_ros import TransformBroadcaster, TransformStamped
from tf2_geometry_msgs import do_transform_pose

# SLAM system imports
import sys
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))
from slam.mapping_system import RobotMappingSystem, SensorType, SensorConfig, RobotState
from slam.evaluation import SLAMEvaluator
from slam.visualization import SLAMVisualizer

logger = logging.getLogger(__name__)


class SLAMNode(Node):
    """
    ROS 2 node for SLAM system.
    
    This node integrates the SLAM system with ROS 2, providing:
    - Real-time sensor data processing
    - Map publishing
    - Robot state estimation
    - TF2 frame management
    """
    
    def __init__(self):
        super().__init__('slam_node')
        
        # Initialize SLAM system
        self.slam_system = RobotMappingSystem(
            grid_size=(200, 200),
            resolution=0.05,
            robot_position=(10.0, 10.0, 0.0),
            seed=42
        )
        
        # Initialize evaluator and visualizer
        self.evaluator = SLAMEvaluator()
        self.visualizer = SLAMVisualizer()
        
        # QoS profiles
        self.qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )
        
        # Initialize publishers
        self._init_publishers()
        
        # Initialize subscribers
        self._init_subscribers()
        
        # Initialize TF broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)
        
        # Timer for periodic updates
        self.timer = self.create_timer(0.1, self.update_callback)
        
        # Performance metrics
        self.metrics = {
            'map_updates': 0,
            'last_update_time': 0.0,
            'processing_times': []
        }
        
        self.get_logger().info("SLAM Node initialized successfully")
    
    def _init_publishers(self):
        """Initialize ROS 2 publishers."""
        # Map publisher
        self.map_pub = self.create_publisher(
            OccupancyGrid,
            '/map',
            self.qos_profile
        )
        
        # Robot pose publisher
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/robot_pose',
            self.qos_profile
        )
        
        # Trajectory publisher
        self.trajectory_pub = self.create_publisher(
            Path,
            '/robot_trajectory',
            self.qos_profile
        )
        
        # Metrics publisher
        self.metrics_pub = self.create_publisher(
            Float32MultiArray,
            '/slam_metrics',
            self.qos_profile
        )
    
    def _init_subscribers(self):
        """Initialize ROS 2 subscribers."""
        # LiDAR subscriber
        self.lidar_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            self.qos_profile
        )
        
        # IMU subscriber
        self.imu_sub = self.create_subscription(
            Imu,
            '/imu',
            self.imu_callback,
            self.qos_profile
        )
        
        # Odometry subscriber
        self.odom_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/odom',
            self.odom_callback,
            self.qos_profile
        )
        
        # Velocity command subscriber
        self.cmd_vel_sub = self.create_subscription(
            Twist,
            '/cmd_vel',
            self.cmd_vel_callback,
            self.qos_profile
        )
    
    def lidar_callback(self, msg: LaserScan):
        """
        Process LiDAR scan data.
        
        Args:
            msg: LaserScan message
        """
        try:
            # Convert LaserScan to range-bearing measurements
            measurements = []
            for i, range_val in enumerate(msg.ranges):
                if msg.range_min <= range_val <= msg.range_max:
                    angle = msg.angle_min + i * msg.angle_increment
                    measurements.append((range_val, angle))
            
            # Update map with LiDAR data
            self.slam_system.update_map_with_measurements(measurements, SensorType.LIDAR)
            
        except Exception as e:
            self.get_logger().error(f"Error processing LiDAR data: {e}")
    
    def imu_callback(self, msg: Imu):
        """
        Process IMU data.
        
        Args:
            msg: Imu message
        """
        try:
            # Extract angular velocity
            omega = msg.angular_velocity.z
            
            # Update robot state with IMU data
            self.slam_system.robot_state.omega = omega
            
        except Exception as e:
            self.get_logger().error(f"Error processing IMU data: {e}")
    
    def odom_callback(self, msg: PoseWithCovarianceStamped):
        """
        Process odometry data.
        
        Args:
            msg: PoseWithCovarianceStamped message
        """
        try:
            # Extract position and orientation
            pose = msg.pose.pose
            x = pose.position.x
            y = pose.position.y
            
            # Extract orientation from quaternion
            q = pose.orientation
            theta = np.arctan2(2 * (q.w * q.z + q.x * q.y), 
                             1 - 2 * (q.y * q.y + q.z * q.z))
            
            # Update robot state
            self.slam_system.robot_state.x = x
            self.slam_system.robot_state.y = y
            self.slam_system.robot_state.theta = theta
            
        except Exception as e:
            self.get_logger().error(f"Error processing odometry data: {e}")
    
    def cmd_vel_callback(self, msg: Twist):
        """
        Process velocity commands.
        
        Args:
            msg: Twist message
        """
        try:
            # Extract velocity commands
            vx = msg.linear.x
            vy = msg.linear.y
            omega = msg.angular.z
            
            # Move robot
            self.slam_system.move_robot((vx, vy, omega), dt=0.1)
            
        except Exception as e:
            self.get_logger().error(f"Error processing velocity command: {e}")
    
    def update_callback(self):
        """Periodic update callback."""
        try:
            # Publish current map
            self._publish_map()
            
            # Publish robot pose
            self._publish_robot_pose()
            
            # Publish trajectory
            self._publish_trajectory()
            
            # Publish TF transforms
            self._publish_transforms()
            
            # Publish metrics
            self._publish_metrics()
            
        except Exception as e:
            self.get_logger().error(f"Error in update callback: {e}")
    
    def _publish_map(self):
        """Publish occupancy grid map."""
        try:
            map_msg = OccupancyGrid()
            map_msg.header.stamp = self.get_clock().now().to_msg()
            map_msg.header.frame_id = 'map'
            
            # Set map metadata
            map_msg.info.resolution = self.slam_system.resolution
            map_msg.info.width = self.slam_system.grid_size[0]
            map_msg.info.height = self.slam_system.grid_size[1]
            map_msg.info.origin.position.x = 0.0
            map_msg.info.origin.position.y = 0.0
            map_msg.info.origin.position.z = 0.0
            map_msg.info.origin.orientation.w = 1.0
            
            # Convert occupancy grid to ROS format
            grid_data = self.slam_system.occupancy_grid.grid
            occupancy_data = (grid_data * 100).astype(np.int8)
            map_msg.data = occupancy_data.flatten().tolist()
            
            self.map_pub.publish(map_msg)
            
        except Exception as e:
            self.get_logger().error(f"Error publishing map: {e}")
    
    def _publish_robot_pose(self):
        """Publish robot pose with covariance."""
        try:
            pose_msg = PoseWithCovarianceStamped()
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.header.frame_id = 'map'
            
            # Set pose
            robot_state = self.slam_system.robot_state
            pose_msg.pose.pose.position.x = robot_state.x
            pose_msg.pose.pose.position.y = robot_state.y
            pose_msg.pose.pose.position.z = 0.0
            
            # Convert theta to quaternion
            pose_msg.pose.pose.orientation.w = np.cos(robot_state.theta / 2)
            pose_msg.pose.pose.orientation.x = 0.0
            pose_msg.pose.pose.orientation.y = 0.0
            pose_msg.pose.pose.orientation.z = np.sin(robot_state.theta / 2)
            
            # Set covariance (simplified)
            covariance = np.zeros(36)
            covariance[0] = 0.1  # x variance
            covariance[7] = 0.1  # y variance
            covariance[35] = 0.1  # theta variance
            pose_msg.pose.covariance = covariance.tolist()
            
            self.pose_pub.publish(pose_msg)
            
        except Exception as e:
            self.get_logger().error(f"Error publishing robot pose: {e}")
    
    def _publish_trajectory(self):
        """Publish robot trajectory."""
        try:
            if len(self.slam_system.trajectory) < 2:
                return
            
            path_msg = Path()
            path_msg.header.stamp = self.get_clock().now().to_msg()
            path_msg.header.frame_id = 'map'
            
            for robot_state in self.slam_system.trajectory:
                pose_stamped = PoseStamped()
                pose_stamped.header.stamp = self.get_clock().now().to_msg()
                pose_stamped.header.frame_id = 'map'
                
                pose_stamped.pose.position.x = robot_state.x
                pose_stamped.pose.position.y = robot_state.y
                pose_stamped.pose.position.z = 0.0
                
                pose_stamped.pose.orientation.w = np.cos(robot_state.theta / 2)
                pose_stamped.pose.orientation.x = 0.0
                pose_stamped.pose.orientation.y = 0.0
                pose_stamped.pose.orientation.z = np.sin(robot_state.theta / 2)
                
                path_msg.poses.append(pose_stamped)
            
            self.trajectory_pub.publish(path_msg)
            
        except Exception as e:
            self.get_logger().error(f"Error publishing trajectory: {e}")
    
    def _publish_transforms(self):
        """Publish TF2 transforms."""
        try:
            # Map to odom transform
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = 'map'
            t.child_frame_id = 'odom'
            
            t.transform.translation.x = 0.0
            t.transform.translation.y = 0.0
            t.transform.translation.z = 0.0
            
            t.transform.rotation.w = 1.0
            t.transform.rotation.x = 0.0
            t.transform.rotation.y = 0.0
            t.transform.rotation.z = 0.0
            
            self.tf_broadcaster.sendTransform(t)
            
            # Odom to base_link transform
            robot_state = self.slam_system.robot_state
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = 'odom'
            t.child_frame_id = 'base_link'
            
            t.transform.translation.x = robot_state.x
            t.transform.translation.y = robot_state.y
            t.transform.translation.z = 0.0
            
            t.transform.rotation.w = np.cos(robot_state.theta / 2)
            t.transform.rotation.x = 0.0
            t.transform.rotation.y = 0.0
            t.transform.rotation.z = np.sin(robot_state.theta / 2)
            
            self.tf_broadcaster.sendTransform(t)
            
        except Exception as e:
            self.get_logger().error(f"Error publishing transforms: {e}")
    
    def _publish_metrics(self):
        """Publish SLAM performance metrics."""
        try:
            metrics_msg = Float32MultiArray()
            
            # Calculate metrics
            metrics = self.slam_system.metrics
            metrics_data = [
                metrics['map_updates'],
                metrics['total_distance'],
                metrics['computation_time'],
                len(self.slam_system.trajectory)
            ]
            
            metrics_msg.data = metrics_data
            self.metrics_pub.publish(metrics_msg)
            
        except Exception as e:
            self.get_logger().error(f"Error publishing metrics: {e}")


def main(args=None):
    """Main function for SLAM node."""
    rclpy.init(args=args)
    
    try:
        slam_node = SLAMNode()
        rclpy.spin(slam_node)
    except KeyboardInterrupt:
        slam_node.get_logger().info("SLAM node shutting down...")
    except Exception as e:
        slam_node.get_logger().error(f"Error in SLAM node: {e}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
