#!/usr/bin/env python3
"""
ROS 2 Visualization Node

This node provides real-time visualization of the SLAM system using RViz2
and publishes visualization markers for the map, trajectory, and robot state.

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
from std_msgs.msg import Header, ColorRGBA
from geometry_msgs.msg import Point, PoseStamped, Vector3
from nav_msgs.msg import OccupancyGrid, Path
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs.msg import LaserScan

# SLAM system imports
import sys
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))
from slam.visualization import SLAMVisualizer

logger = logging.getLogger(__name__)


class VisualizationNode(Node):
    """
    ROS 2 node for SLAM visualization.
    
    This node provides real-time visualization of:
    - Occupancy grid map
    - Robot trajectory
    - Robot position and orientation
    - Sensor data (LiDAR scans)
    - Performance metrics
    """
    
    def __init__(self):
        super().__init__('visualization_node')
        
        # Initialize visualizer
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
        
        # Timer for periodic updates
        self.timer = self.create_timer(0.1, self.update_callback)
        
        # Visualization data
        self.current_map = None
        self.current_trajectory = []
        self.current_robot_pose = None
        self.current_lidar_data = None
        
        self.get_logger().info("Visualization Node initialized successfully")
    
    def _init_publishers(self):
        """Initialize ROS 2 publishers."""
        # Robot marker publisher
        self.robot_marker_pub = self.create_publisher(
            Marker,
            '/visualization/robot_marker',
            self.qos_profile
        )
        
        # Trajectory marker publisher
        self.trajectory_marker_pub = self.create_publisher(
            Marker,
            '/visualization/trajectory_marker',
            self.qos_profile
        )
        
        # LiDAR marker publisher
        self.lidar_marker_pub = self.create_publisher(
            MarkerArray,
            '/visualization/lidar_markers',
            self.qos_profile
        )
        
        # Map marker publisher
        self.map_marker_pub = self.create_publisher(
            MarkerArray,
            '/visualization/map_markers',
            self.qos_profile
        )
    
    def _init_subscribers(self):
        """Initialize ROS 2 subscribers."""
        # Map subscriber
        self.map_sub = self.create_subscription(
            OccupancyGrid,
            '/map',
            self.map_callback,
            self.qos_profile
        )
        
        # Trajectory subscriber
        self.trajectory_sub = self.create_subscription(
            Path,
            '/robot_trajectory',
            self.trajectory_callback,
            self.qos_profile
        )
        
        # Robot pose subscriber
        self.pose_sub = self.create_subscription(
            PoseStamped,
            '/robot_pose',
            self.pose_callback,
            self.qos_profile
        )
        
        # LiDAR subscriber
        self.lidar_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            self.qos_profile
        )
    
    def map_callback(self, msg: OccupancyGrid):
        """Process occupancy grid map."""
        try:
            self.current_map = msg
            self._publish_map_markers()
        except Exception as e:
            self.get_logger().error(f"Error processing map: {e}")
    
    def trajectory_callback(self, msg: Path):
        """Process robot trajectory."""
        try:
            self.current_trajectory = msg.poses
            self._publish_trajectory_marker()
        except Exception as e:
            self.get_logger().error(f"Error processing trajectory: {e}")
    
    def pose_callback(self, msg: PoseStamped):
        """Process robot pose."""
        try:
            self.current_robot_pose = msg
            self._publish_robot_marker()
        except Exception as e:
            self.get_logger().error(f"Error processing pose: {e}")
    
    def lidar_callback(self, msg: LaserScan):
        """Process LiDAR scan data."""
        try:
            self.current_lidar_data = msg
            self._publish_lidar_markers()
        except Exception as e:
            self.get_logger().error(f"Error processing LiDAR data: {e}")
    
    def update_callback(self):
        """Periodic update callback."""
        try:
            # Update visualization markers
            if self.current_map:
                self._publish_map_markers()
            
            if self.current_trajectory:
                self._publish_trajectory_marker()
            
            if self.current_robot_pose:
                self._publish_robot_marker()
            
            if self.current_lidar_data:
                self._publish_lidar_markers()
                
        except Exception as e:
            self.get_logger().error(f"Error in update callback: {e}")
    
    def _publish_robot_marker(self):
        """Publish robot position and orientation marker."""
        if not self.current_robot_pose:
            return
        
        try:
            marker = Marker()
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.header.frame_id = 'map'
            marker.ns = 'robot'
            marker.id = 0
            marker.type = Marker.ARROW
            marker.action = Marker.ADD
            
            # Set position
            marker.pose.position.x = self.current_robot_pose.pose.position.x
            marker.pose.position.y = self.current_robot_pose.pose.position.y
            marker.pose.position.z = 0.0
            
            # Set orientation
            marker.pose.orientation = self.current_robot_pose.pose.orientation
            
            # Set scale
            marker.scale.x = 0.5  # Arrow length
            marker.scale.y = 0.1  # Arrow width
            marker.scale.z = 0.1  # Arrow height
            
            # Set color (red)
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0
            
            self.robot_marker_pub.publish(marker)
            
        except Exception as e:
            self.get_logger().error(f"Error publishing robot marker: {e}")
    
    def _publish_trajectory_marker(self):
        """Publish robot trajectory marker."""
        if not self.current_trajectory:
            return
        
        try:
            marker = Marker()
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.header.frame_id = 'map'
            marker.ns = 'trajectory'
            marker.id = 0
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            
            # Set points
            for pose_stamped in self.current_trajectory:
                point = Point()
                point.x = pose_stamped.pose.position.x
                point.y = pose_stamped.pose.position.y
                point.z = 0.0
                marker.points.append(point)
            
            # Set scale
            marker.scale.x = 0.05  # Line width
            
            # Set color (blue)
            marker.color.r = 0.0
            marker.color.g = 0.0
            marker.color.b = 1.0
            marker.color.a = 0.8
            
            self.trajectory_marker_pub.publish(marker)
            
        except Exception as e:
            self.get_logger().error(f"Error publishing trajectory marker: {e}")
    
    def _publish_lidar_markers(self):
        """Publish LiDAR scan markers."""
        if not self.current_lidar_data or not self.current_robot_pose:
            return
        
        try:
            marker_array = MarkerArray()
            
            # Robot position
            robot_x = self.current_robot_pose.pose.position.x
            robot_y = self.current_robot_pose.pose.position.y
            
            # Extract orientation from quaternion
            q = self.current_robot_pose.pose.orientation
            robot_theta = np.arctan2(2 * (q.w * q.z + q.x * q.y), 
                                   1 - 2 * (q.y * q.y + q.z * q.z))
            
            # Create markers for each LiDAR point
            for i, range_val in enumerate(self.current_lidar_data.ranges):
                if (self.current_lidar_data.range_min <= range_val <= 
                    self.current_lidar_data.range_max):
                    
                    marker = Marker()
                    marker.header.stamp = self.get_clock().now().to_msg()
                    marker.header.frame_id = 'map'
                    marker.ns = 'lidar_points'
                    marker.id = i
                    marker.type = Marker.SPHERE
                    marker.action = Marker.ADD
                    
                    # Calculate point position
                    angle = (self.current_lidar_data.angle_min + 
                            i * self.current_lidar_data.angle_increment)
                    point_x = robot_x + range_val * np.cos(robot_theta + angle)
                    point_y = robot_y + range_val * np.sin(robot_theta + angle)
                    
                    marker.pose.position.x = point_x
                    marker.pose.position.y = point_y
                    marker.pose.position.z = 0.0
                    marker.pose.orientation.w = 1.0
                    
                    # Set scale
                    marker.scale.x = 0.05
                    marker.scale.y = 0.05
                    marker.scale.z = 0.05
                    
                    # Set color (yellow)
                    marker.color.r = 1.0
                    marker.color.g = 1.0
                    marker.color.b = 0.0
                    marker.color.a = 0.7
                    
                    marker_array.markers.append(marker)
            
            self.lidar_marker_pub.publish(marker_array)
            
        except Exception as e:
            self.get_logger().error(f"Error publishing LiDAR markers: {e}")
    
    def _publish_map_markers(self):
        """Publish occupancy grid map markers."""
        if not self.current_map:
            return
        
        try:
            marker_array = MarkerArray()
            
            # Create markers for occupied cells
            width = self.current_map.info.width
            height = self.current_map.info.height
            resolution = self.current_map.info.resolution
            
            marker_id = 0
            for y in range(height):
                for x in range(width):
                    idx = y * width + x
                    occupancy = self.current_map.data[idx]
                    
                    if occupancy > 50:  # Occupied cell
                        marker = Marker()
                        marker.header.stamp = self.get_clock().now().to_msg()
                        marker.header.frame_id = 'map'
                        marker.ns = 'map_obstacles'
                        marker.id = marker_id
                        marker.type = Marker.CUBE
                        marker.action = Marker.ADD
                        
                        # Calculate world position
                        world_x = x * resolution
                        world_y = y * resolution
                        
                        marker.pose.position.x = world_x
                        marker.pose.position.y = world_y
                        marker.pose.position.z = 0.0
                        marker.pose.orientation.w = 1.0
                        
                        # Set scale
                        marker.scale.x = resolution
                        marker.scale.y = resolution
                        marker.scale.z = 0.1
                        
                        # Set color (black)
                        marker.color.r = 0.0
                        marker.color.g = 0.0
                        marker.color.b = 0.0
                        marker.color.a = 0.8
                        
                        marker_array.markers.append(marker)
                        marker_id += 1
            
            self.map_marker_pub.publish(marker_array)
            
        except Exception as e:
            self.get_logger().error(f"Error publishing map markers: {e}")


def main(args=None):
    """Main function for visualization node."""
    rclpy.init(args=args)
    
    try:
        viz_node = VisualizationNode()
        rclpy.spin(viz_node)
    except KeyboardInterrupt:
        viz_node.get_logger().info("Visualization node shutting down...")
    except Exception as e:
        viz_node.get_logger().error(f"Error in visualization node: {e}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
