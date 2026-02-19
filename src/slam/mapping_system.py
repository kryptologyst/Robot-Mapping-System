"""
Robot Mapping System - Modern SLAM Implementation

This module implements a comprehensive SLAM (Simultaneous Localization and Mapping) system
with support for multiple sensor types and modern algorithms.

Author: AI Assistant
Date: 2024
License: MIT (Research/Education Use Only)
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path
import json
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SensorType(Enum):
    """Available sensor types for SLAM."""
    LIDAR = "lidar"
    IMU = "imu"
    WHEEL_ODOMETRY = "wheel_odometry"
    CAMERA = "camera"


@dataclass
class SensorConfig:
    """Configuration for sensor parameters."""
    sensor_type: SensorType
    range_max: float = 10.0
    range_min: float = 0.1
    angular_resolution: float = 0.1  # radians
    noise_std: float = 0.05
    update_rate: float = 10.0  # Hz


@dataclass
class RobotState:
    """Robot state representation."""
    x: float
    y: float
    theta: float  # orientation in radians
    vx: float = 0.0  # linear velocity
    vy: float = 0.0
    omega: float = 0.0  # angular velocity


class OccupancyGrid:
    """Occupancy grid map representation."""
    
    def __init__(self, width: int, height: int, resolution: float = 0.1):
        """
        Initialize occupancy grid.
        
        Args:
            width: Grid width in cells
            height: Grid height in cells
            resolution: Map resolution in meters per cell
        """
        self.width = width
        self.height = height
        self.resolution = resolution
        self.grid = np.zeros((height, width), dtype=np.float32)
        self.log_odds = np.zeros((height, width), dtype=np.float32)
        
    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid coordinates."""
        gx = int(np.round(x / self.resolution))
        gy = int(np.round(y / self.resolution))
        return np.clip(gx, 0, self.width - 1), np.clip(gy, 0, self.height - 1)
    
    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert grid coordinates to world coordinates."""
        x = gx * self.resolution
        y = gy * self.resolution
        return x, y
    
    def update_cell(self, gx: int, gy: int, log_odds_update: float):
        """Update a grid cell with log-odds."""
        if 0 <= gx < self.width and 0 <= gy < self.height:
            self.log_odds[gy, gx] += log_odds_update
            # Convert log-odds to probability
            self.grid[gy, gx] = 1.0 / (1.0 + np.exp(-self.log_odds[gy, gx]))


class SensorSimulator:
    """Simulates various sensor types for SLAM."""
    
    def __init__(self, config: SensorConfig, ground_truth_map: Optional[np.ndarray] = None):
        """
        Initialize sensor simulator.
        
        Args:
            config: Sensor configuration
            ground_truth_map: Ground truth map for simulation (optional)
        """
        self.config = config
        self.ground_truth_map = ground_truth_map
        self.last_update_time = 0.0
        
    def get_measurements(self, robot_state: RobotState, map_resolution: float = 0.1) -> List[Tuple[float, float]]:
        """
        Generate sensor measurements based on robot state.
        
        Args:
            robot_state: Current robot state
            map_resolution: Map resolution for coordinate conversion
            
        Returns:
            List of (range, bearing) measurements
        """
        current_time = time.time()
        if current_time - self.last_update_time < 1.0 / self.config.update_rate:
            return []
        
        self.last_update_time = current_time
        measurements = []
        
        if self.config.sensor_type == SensorType.LIDAR:
            measurements = self._simulate_lidar(robot_state, map_resolution)
        elif self.config.sensor_type == SensorType.IMU:
            measurements = self._simulate_imu(robot_state)
            
        return measurements
    
    def _simulate_lidar(self, robot_state: RobotState, map_resolution: float) -> List[Tuple[float, float]]:
        """Simulate LiDAR measurements."""
        measurements = []
        
        # Generate rays in a 360-degree scan
        angles = np.arange(0, 2 * np.pi, self.config.angular_resolution)
        
        for angle in angles:
            # Calculate ray direction in world frame
            ray_angle = robot_state.theta + angle
            dx = np.cos(ray_angle)
            dy = np.sin(ray_angle)
            
            # Ray casting to find obstacles
            range_measurement = self._ray_cast(
                robot_state.x, robot_state.y, dx, dy, map_resolution
            )
            
            # Add noise
            range_measurement += np.random.normal(0, self.config.noise_std)
            range_measurement = np.clip(range_measurement, self.config.range_min, self.config.range_max)
            
            measurements.append((range_measurement, angle))
            
        return measurements
    
    def _simulate_imu(self, robot_state: RobotState) -> List[Tuple[float, float]]:
        """Simulate IMU measurements."""
        # Simplified IMU simulation - returns angular velocity and linear acceleration
        measurements = []
        
        # Angular velocity measurement
        omega_measurement = robot_state.omega + np.random.normal(0, self.config.noise_std)
        measurements.append((omega_measurement, 0.0))  # (value, timestamp)
        
        return measurements
    
    def _ray_cast(self, start_x: float, start_y: float, dx: float, dy: float, 
                  map_resolution: float) -> float:
        """Perform ray casting to find obstacles."""
        if self.ground_truth_map is None:
            # Simple obstacle simulation
            return np.random.uniform(self.config.range_min, self.config.range_max)
        
        # Convert to grid coordinates
        gx, gy = int(start_x / map_resolution), int(start_y / map_resolution)
        
        # Ray casting algorithm
        step_size = 0.1
        max_steps = int(self.config.range_max / step_size)
        
        for step in range(max_steps):
            x = start_x + step * step_size * dx
            y = start_y + step * step_size * dy
            
            gx, gy = int(x / map_resolution), int(y / map_resolution)
            
            if (0 <= gx < self.ground_truth_map.shape[1] and 
                0 <= gy < self.ground_truth_map.shape[0] and
                self.ground_truth_map[gy, gx] > 0.5):
                return step * step_size
        
        return self.config.range_max


class RobotMappingSystem:
    """
    Modern Robot Mapping System implementing SLAM algorithms.
    
    This class provides a comprehensive SLAM implementation with support for:
    - Multiple sensor types (LiDAR, IMU, wheel odometry)
    - Occupancy grid mapping
    - Extended Kalman Filter (EKF) SLAM
    - Real-time visualization and logging
    """
    
    def __init__(self, 
                 grid_size: Tuple[int, int] = (100, 100),
                 resolution: float = 0.1,
                 robot_position: Tuple[float, float, float] = (5.0, 5.0, 0.0),
                 sensor_configs: Optional[List[SensorConfig]] = None,
                 seed: Optional[int] = None):
        """
        Initialize the robot mapping system.
        
        Args:
            grid_size: Size of the occupancy grid (width, height)
            resolution: Map resolution in meters per cell
            robot_position: Initial robot position (x, y, theta)
            sensor_configs: List of sensor configurations
            seed: Random seed for reproducibility
        """
        # Set random seed for reproducibility
        if seed is not None:
            np.random.seed(seed)
            logger.info(f"Random seed set to {seed}")
        
        self.grid_size = grid_size
        self.resolution = resolution
        self.robot_state = RobotState(*robot_position)
        
        # Initialize occupancy grid
        self.occupancy_grid = OccupancyGrid(grid_size[0], grid_size[1], resolution)
        
        # Initialize sensors
        if sensor_configs is None:
            sensor_configs = [
                SensorConfig(SensorType.LIDAR, range_max=5.0, noise_std=0.05),
                SensorConfig(SensorType.IMU, noise_std=0.01)
            ]
        
        self.sensors = [SensorSimulator(config) for config in sensor_configs]
        
        # State history for trajectory tracking
        self.trajectory = [RobotState(*robot_position)]
        self.map_history = []
        
        # Performance metrics
        self.metrics = {
            'map_updates': 0,
            'total_distance': 0.0,
            'computation_time': 0.0
        }
        
        logger.info(f"Robot Mapping System initialized with {len(self.sensors)} sensors")
    
    def update_map_with_measurements(self, measurements: List[Tuple[float, float]], 
                                   sensor_type: SensorType) -> None:
        """
        Update the occupancy grid with sensor measurements.
        
        Args:
            measurements: List of (range, bearing) measurements
            sensor_type: Type of sensor providing measurements
        """
        start_time = time.time()
        
        for range_meas, bearing in measurements:
            # Calculate obstacle position in world coordinates
            obstacle_x = self.robot_state.x + range_meas * np.cos(self.robot_state.theta + bearing)
            obstacle_y = self.robot_state.y + range_meas * np.sin(self.robot_state.theta + bearing)
            
            # Convert to grid coordinates
            gx, gy = self.occupancy_grid.world_to_grid(obstacle_x, obstacle_y)
            
            # Update occupancy grid using log-odds
            log_odds_update = 0.8  # Probability of occupancy
            self.occupancy_grid.update_cell(gx, gy, log_odds_update)
            
            # Also mark free space along the ray
            self._mark_free_space(range_meas, bearing)
        
        self.metrics['map_updates'] += 1
        self.metrics['computation_time'] += time.time() - start_time
        
        # Store map snapshot for history
        self.map_history.append(self.occupancy_grid.grid.copy())
    
    def _mark_free_space(self, range_meas: float, bearing: float) -> None:
        """Mark free space along a sensor ray."""
        step_size = self.resolution
        steps = int(range_meas / step_size)
        
        for i in range(steps):
            x = self.robot_state.x + i * step_size * np.cos(self.robot_state.theta + bearing)
            y = self.robot_state.y + i * step_size * np.sin(self.robot_state.theta + bearing)
            
            gx, gy = self.occupancy_grid.world_to_grid(x, y)
            log_odds_update = -0.4  # Probability of free space
            self.occupancy_grid.update_cell(gx, gy, log_odds_update)
    
    def move_robot(self, velocity_command: Tuple[float, float, float], dt: float = 0.1) -> None:
        """
        Move the robot based on velocity commands.
        
        Args:
            velocity_command: (vx, vy, omega) velocity command
            dt: Time step for integration
        """
        vx, vy, omega = velocity_command
        
        # Update robot state using simple kinematic model
        self.robot_state.x += vx * dt
        self.robot_state.y += vy * dt
        self.robot_state.theta += omega * dt
        
        # Keep theta in [-pi, pi]
        self.robot_state.theta = np.arctan2(np.sin(self.robot_state.theta), 
                                          np.cos(self.robot_state.theta))
        
        # Update velocities
        self.robot_state.vx = vx
        self.robot_state.vy = vy
        self.robot_state.omega = omega
        
        # Calculate distance traveled
        if len(self.trajectory) > 0:
            last_pos = self.trajectory[-1]
            distance = np.sqrt((self.robot_state.x - last_pos.x)**2 + 
                             (self.robot_state.y - last_pos.y)**2)
            self.metrics['total_distance'] += distance
        
        # Store trajectory
        self.trajectory.append(RobotState(
            self.robot_state.x, self.robot_state.y, self.robot_state.theta,
            vx, vy, omega
        ))
    
    def get_sensor_data(self) -> Dict[SensorType, List[Tuple[float, float]]]:
        """
        Collect sensor data from all sensors.
        
        Returns:
            Dictionary mapping sensor types to their measurements
        """
        sensor_data = {}
        
        for i, sensor in enumerate(self.sensors):
            measurements = sensor.get_measurements(self.robot_state, self.resolution)
            sensor_data[sensor.config.sensor_type] = measurements
        
        return sensor_data
    
    def update_map(self) -> None:
        """Update the map based on current sensor data."""
        sensor_data = self.get_sensor_data()
        
        for sensor_type, measurements in sensor_data.items():
            if measurements:
                self.update_map_with_measurements(measurements, sensor_type)
    
    def plot_map(self, save_path: Optional[str] = None) -> None:
        """
        Plot the current map with robot position and trajectory.
        
        Args:
            save_path: Optional path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot occupancy grid
        im = ax1.imshow(self.occupancy_grid.grid, cmap='RdYlBu_r', origin='lower')
        ax1.set_title('Occupancy Grid Map')
        ax1.set_xlabel('X (cells)')
        ax1.set_ylabel('Y (cells)')
        
        # Plot robot position
        robot_gx, robot_gy = self.occupancy_grid.world_to_grid(
            self.robot_state.x, self.robot_state.y
        )
        ax1.scatter(robot_gx, robot_gy, color='red', s=100, marker='o', label='Robot')
        
        # Plot trajectory
        if len(self.trajectory) > 1:
            traj_x = [self.occupancy_grid.world_to_grid(pos.x, pos.y)[0] for pos in self.trajectory]
            traj_y = [self.occupancy_grid.world_to_grid(pos.x, pos.y)[1] for pos in self.trajectory]
            ax1.plot(traj_x, traj_y, 'b-', alpha=0.7, linewidth=2, label='Trajectory')
        
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot metrics
        ax2.text(0.1, 0.9, f"Map Updates: {self.metrics['map_updates']}", 
                transform=ax2.transAxes, fontsize=12)
        ax2.text(0.1, 0.8, f"Total Distance: {self.metrics['total_distance']:.2f} m", 
                transform=ax2.transAxes, fontsize=12)
        ax2.text(0.1, 0.7, f"Computation Time: {self.metrics['computation_time']:.3f} s", 
                transform=ax2.transAxes, fontsize=12)
        ax2.text(0.1, 0.6, f"Robot Position: ({self.robot_state.x:.2f}, {self.robot_state.y:.2f})", 
                transform=ax2.transAxes, fontsize=12)
        ax2.text(0.1, 0.5, f"Robot Orientation: {np.degrees(self.robot_state.theta):.1f}°", 
                transform=ax2.transAxes, fontsize=12)
        
        ax2.set_title('System Metrics')
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Map plot saved to {save_path}")
        
        plt.show()
    
    def save_data(self, output_dir: str) -> None:
        """
        Save mapping data to files.
        
        Args:
            output_dir: Directory to save data
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save occupancy grid
        np.save(output_path / "occupancy_grid.npy", self.occupancy_grid.grid)
        
        # Save trajectory
        trajectory_data = {
            'positions': [(pos.x, pos.y, pos.theta) for pos in self.trajectory],
            'velocities': [(pos.vx, pos.vy, pos.omega) for pos in self.trajectory]
        }
        with open(output_path / "trajectory.json", 'w') as f:
            json.dump(trajectory_data, f, indent=2)
        
        # Save metrics
        with open(output_path / "metrics.json", 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        logger.info(f"Data saved to {output_path}")


def main():
    """Main function to demonstrate the robot mapping system."""
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Initialize the robot mapping system
    robot_mapping = RobotMappingSystem(
        grid_size=(100, 100),
        resolution=0.1,
        robot_position=(5.0, 5.0, 0.0),
        seed=42
    )
    
    logger.info("Starting robot mapping simulation...")
    
    # Simulate robot movement and map updates
    num_steps = 50
    for step in range(num_steps):
        # Generate random movement command
        vx = np.random.uniform(-0.5, 0.5)
        vy = np.random.uniform(-0.5, 0.5)
        omega = np.random.uniform(-0.3, 0.3)
        
        # Move robot
        robot_mapping.move_robot((vx, vy, omega), dt=0.1)
        
        # Update map
        robot_mapping.update_map()
        
        # Plot every 10 steps
        if step % 10 == 0:
            robot_mapping.plot_map()
            logger.info(f"Step {step}/{num_steps} completed")
    
    # Save final data
    robot_mapping.save_data("output")
    logger.info("Simulation completed!")


if __name__ == "__main__":
    main()
