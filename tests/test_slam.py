"""
Test suite for SLAM system.

This module contains comprehensive tests for the SLAM system including:
- Unit tests for individual components
- Integration tests for system functionality
- Performance tests for benchmarking
- Property-based tests for robustness

Author: AI Assistant
Date: 2024
License: MIT (Research/Education Use Only)
"""

import pytest
import numpy as np
import tempfile
import shutil
from pathlib import Path
from typing import List, Tuple, Dict, Any
import time

# Add src to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from slam.mapping_system import (
    RobotMappingSystem, SensorType, SensorConfig, RobotState, OccupancyGrid
)
from slam.evaluation import SLAMEvaluator
from slam.visualization import SLAMVisualizer


class TestRobotState:
    """Test cases for RobotState class."""
    
    def test_robot_state_initialization(self):
        """Test robot state initialization."""
        state = RobotState(1.0, 2.0, 0.5)
        assert state.x == 1.0
        assert state.y == 2.0
        assert state.theta == 0.5
        assert state.vx == 0.0
        assert state.vy == 0.0
        assert state.omega == 0.0
    
    def test_robot_state_with_velocities(self):
        """Test robot state with velocities."""
        state = RobotState(1.0, 2.0, 0.5, 0.1, 0.2, 0.3)
        assert state.vx == 0.1
        assert state.vy == 0.2
        assert state.omega == 0.3


class TestOccupancyGrid:
    """Test cases for OccupancyGrid class."""
    
    def test_grid_initialization(self):
        """Test occupancy grid initialization."""
        grid = OccupancyGrid(10, 10, 0.1)
        assert grid.width == 10
        assert grid.height == 10
        assert grid.resolution == 0.1
        assert grid.grid.shape == (10, 10)
        assert np.all(grid.grid == 0.0)
    
    def test_world_to_grid_conversion(self):
        """Test world to grid coordinate conversion."""
        grid = OccupancyGrid(10, 10, 0.1)
        
        # Test basic conversion
        gx, gy = grid.world_to_grid(0.5, 0.3)
        assert gx == 5
        assert gy == 3
        
        # Test boundary clipping
        gx, gy = grid.world_to_grid(-1.0, 15.0)
        assert gx == 0
        assert gy == 9
    
    def test_grid_to_world_conversion(self):
        """Test grid to world coordinate conversion."""
        grid = OccupancyGrid(10, 10, 0.1)
        
        x, y = grid.grid_to_world(5, 3)
        assert x == 0.5
        assert y == 0.3
    
    def test_cell_update(self):
        """Test cell update functionality."""
        grid = OccupancyGrid(10, 10, 0.1)
        
        # Update a cell
        grid.update_cell(5, 5, 1.0)
        
        # Check that probability increased
        assert grid.grid[5, 5] > 0.5
        
        # Update with negative value
        grid.update_cell(5, 5, -1.0)
        
        # Check that probability decreased
        assert grid.grid[5, 5] < 0.5


class TestSensorConfig:
    """Test cases for SensorConfig class."""
    
    def test_sensor_config_initialization(self):
        """Test sensor configuration initialization."""
        config = SensorConfig(SensorType.LIDAR, range_max=5.0, noise_std=0.05)
        assert config.sensor_type == SensorType.LIDAR
        assert config.range_max == 5.0
        assert config.noise_std == 0.05
        assert config.update_rate == 10.0  # default value


class TestRobotMappingSystem:
    """Test cases for RobotMappingSystem class."""
    
    @pytest.fixture
    def slam_system(self):
        """Create a SLAM system for testing."""
        return RobotMappingSystem(
            grid_size=(50, 50),
            resolution=0.1,
            robot_position=(2.5, 2.5, 0.0),
            seed=42
        )
    
    def test_slam_initialization(self, slam_system):
        """Test SLAM system initialization."""
        assert slam_system.grid_size == (50, 50)
        assert slam_system.resolution == 0.1
        assert slam_system.robot_state.x == 2.5
        assert slam_system.robot_state.y == 2.5
        assert slam_system.robot_state.theta == 0.0
        assert len(slam_system.trajectory) == 1
    
    def test_robot_movement(self, slam_system):
        """Test robot movement functionality."""
        initial_x = slam_system.robot_state.x
        initial_y = slam_system.robot_state.y
        
        # Move robot
        slam_system.move_robot((0.1, 0.0, 0.0), dt=0.1)
        
        # Check position update
        assert slam_system.robot_state.x == initial_x + 0.01
        assert slam_system.robot_state.y == initial_y
        assert len(slam_system.trajectory) == 2
    
    def test_map_update(self, slam_system):
        """Test map update functionality."""
        initial_updates = slam_system.metrics['map_updates']
        
        # Create mock measurements
        measurements = [(1.0, 0.0), (2.0, np.pi/2)]
        
        # Update map
        slam_system.update_map_with_measurements(measurements, SensorType.LIDAR)
        
        # Check that map was updated
        assert slam_system.metrics['map_updates'] == initial_updates + 1
    
    def test_boundary_constraints(self, slam_system):
        """Test that robot stays within grid bounds."""
        # Move robot to boundary
        slam_system.move_robot((10.0, 10.0, 0.0), dt=1.0)
        
        # Check that robot is within bounds
        assert 0 <= slam_system.robot_state.x < slam_system.grid_size[0] * slam_system.resolution
        assert 0 <= slam_system.robot_state.y < slam_system.grid_size[1] * slam_system.resolution
    
    def test_trajectory_tracking(self, slam_system):
        """Test trajectory tracking functionality."""
        # Move robot multiple times
        for i in range(5):
            slam_system.move_robot((0.1, 0.0, 0.0), dt=0.1)
        
        # Check trajectory length
        assert len(slam_system.trajectory) == 6
        
        # Check trajectory consistency
        for i, state in enumerate(slam_system.trajectory):
            assert isinstance(state, RobotState)
    
    def test_sensor_data_collection(self, slam_system):
        """Test sensor data collection."""
        sensor_data = slam_system.get_sensor_data()
        
        # Check that sensor data is returned
        assert isinstance(sensor_data, dict)
        
        # Check sensor types
        for sensor_type in sensor_data.keys():
            assert isinstance(sensor_type, SensorType)
    
    def test_performance_metrics(self, slam_system):
        """Test performance metrics tracking."""
        # Perform some operations
        slam_system.move_robot((0.1, 0.0, 0.0), dt=0.1)
        slam_system.update_map()
        
        # Check metrics
        assert slam_system.metrics['map_updates'] >= 0
        assert slam_system.metrics['total_distance'] >= 0
        assert slam_system.metrics['computation_time'] >= 0


class TestSLAMEvaluator:
    """Test cases for SLAMEvaluator class."""
    
    @pytest.fixture
    def evaluator(self):
        """Create an evaluator for testing."""
        # Create ground truth trajectory
        gt_trajectory = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
        
        # Create ground truth map
        gt_map = np.zeros((10, 10))
        gt_map[5, 5] = 1.0  # Single obstacle
        
        return SLAMEvaluator(gt_trajectory, gt_map)
    
    def test_evaluator_initialization(self, evaluator):
        """Test evaluator initialization."""
        assert evaluator.ground_truth_trajectory is not None
        assert evaluator.ground_truth_map is not None
    
    def test_trajectory_evaluation(self, evaluator):
        """Test trajectory evaluation."""
        # Create estimated trajectory (slightly different from ground truth)
        est_trajectory = [(0.1, 0.1, 0.1), (1.1, 0.1, 0.1), (2.1, 0.1, 0.1)]
        
        metrics = evaluator.evaluate_trajectory(est_trajectory)
        
        # Check that metrics are returned
        assert 'ate_translation' in metrics
        assert 'ate_rotation' in metrics
        assert 'rpe_translation' in metrics
        assert 'rpe_rotation' in metrics
        
        # Check that metrics are non-negative
        assert metrics['ate_translation'] >= 0
        assert metrics['ate_rotation'] >= 0
        assert metrics['rpe_translation'] >= 0
        assert metrics['rpe_rotation'] >= 0
    
    def test_map_evaluation(self, evaluator):
        """Test map evaluation."""
        # Create estimated map
        est_map = np.zeros((10, 10))
        est_map[5, 5] = 0.8  # Similar obstacle
        
        metrics = evaluator.evaluate_map(est_map)
        
        # Check that metrics are returned
        assert 'map_accuracy' in metrics
        assert 'map_precision' in metrics
        assert 'map_recall' in metrics
        
        # Check that metrics are in valid range
        assert 0 <= metrics['map_accuracy'] <= 1
        assert 0 <= metrics['map_precision'] <= 1
        assert 0 <= metrics['map_recall'] <= 1
    
    def test_loop_closure_evaluation(self, evaluator):
        """Test loop closure evaluation."""
        trajectory = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.1, 0.1, 0.0)]
        loop_closures = [(0, 2)]  # Loop closure between first and last pose
        
        metrics = evaluator.evaluate_loop_closure(trajectory, loop_closures)
        
        # Check that metrics are returned
        assert 'loop_closure_precision' in metrics
        assert 'loop_closure_recall' in metrics
        
        # Check that metrics are in valid range
        assert 0 <= metrics['loop_closure_precision'] <= 1
        assert 0 <= metrics['loop_closure_recall'] <= 1


class TestSLAMVisualizer:
    """Test cases for SLAMVisualizer class."""
    
    @pytest.fixture
    def visualizer(self):
        """Create a visualizer for testing."""
        return SLAMVisualizer()
    
    def test_visualizer_initialization(self, visualizer):
        """Test visualizer initialization."""
        assert visualizer.figsize == (12, 8)
        assert 'robot' in visualizer.colors
        assert 'trajectory' in visualizer.colors
    
    def test_plotly_export(self, visualizer):
        """Test Plotly export functionality."""
        # Create test data
        occupancy_grid = np.random.rand(10, 10)
        robot_position = (5.0, 5.0, 0.0)
        trajectory = [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (5.0, 5.0, 0.0)]
        
        # Export to Plotly
        fig = visualizer.export_to_plotly(occupancy_grid, robot_position, trajectory)
        
        # Check that figure is created
        assert fig is not None
        assert len(fig.data) >= 2  # At least map and robot markers


class TestIntegration:
    """Integration tests for the complete SLAM system."""
    
    def test_complete_slam_workflow(self):
        """Test complete SLAM workflow."""
        # Initialize SLAM system
        slam = RobotMappingSystem(
            grid_size=(20, 20),
            resolution=0.1,
            robot_position=(1.0, 1.0, 0.0),
            seed=42
        )
        
        # Run simulation
        for i in range(10):
            # Move robot
            slam.move_robot((0.1, 0.0, 0.05), dt=0.1)
            
            # Update map
            slam.update_map()
        
        # Check that system worked
        assert len(slam.trajectory) == 11
        assert slam.metrics['map_updates'] > 0
        assert slam.metrics['total_distance'] > 0
    
    def test_data_save_and_load(self):
        """Test data saving and loading functionality."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create SLAM system
            slam = RobotMappingSystem(
                grid_size=(10, 10),
                resolution=0.1,
                robot_position=(1.0, 1.0, 0.0),
                seed=42
            )
            
            # Run some operations
            slam.move_robot((0.1, 0.0, 0.0), dt=0.1)
            slam.update_map()
            
            # Save data
            slam.save_data(temp_dir)
            
            # Check that files were created
            output_path = Path(temp_dir)
            assert (output_path / "occupancy_grid.npy").exists()
            assert (output_path / "trajectory.json").exists()
            assert (output_path / "metrics.json").exists()
    
    def test_evaluation_workflow(self):
        """Test complete evaluation workflow."""
        # Create ground truth
        gt_trajectory = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
        gt_map = np.zeros((10, 10))
        gt_map[5, 5] = 1.0
        
        # Create evaluator
        evaluator = SLAMEvaluator(gt_trajectory, gt_map)
        
        # Create estimated data
        est_trajectory = [(0.1, 0.1, 0.1), (1.1, 0.1, 0.1), (2.1, 0.1, 0.1)]
        est_map = np.zeros((10, 10))
        est_map[5, 5] = 0.8
        
        # Evaluate
        traj_metrics = evaluator.evaluate_trajectory(est_trajectory)
        map_metrics = evaluator.evaluate_map(est_map)
        
        # Check that evaluation worked
        assert len(traj_metrics) > 0
        assert len(map_metrics) > 0


class TestPerformance:
    """Performance tests for benchmarking."""
    
    @pytest.mark.slow
    def test_slam_performance(self):
        """Test SLAM system performance."""
        # Create SLAM system
        slam = RobotMappingSystem(
            grid_size=(100, 100),
            resolution=0.05,
            robot_position=(5.0, 5.0, 0.0),
            seed=42
        )
        
        # Measure performance
        start_time = time.time()
        
        # Run simulation
        for i in range(100):
            slam.move_robot((0.1, 0.0, 0.05), dt=0.1)
            slam.update_map()
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Check performance (should complete in reasonable time)
        assert total_time < 10.0  # Should complete in less than 10 seconds
        
        # Check that system is functional
        assert len(slam.trajectory) == 101
        assert slam.metrics['map_updates'] > 0
    
    @pytest.mark.slow
    def test_memory_usage(self):
        """Test memory usage of SLAM system."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Create large SLAM system
        slam = RobotMappingSystem(
            grid_size=(200, 200),
            resolution=0.05,
            robot_position=(10.0, 10.0, 0.0),
            seed=42
        )
        
        # Run simulation
        for i in range(50):
            slam.move_robot((0.1, 0.0, 0.05), dt=0.1)
            slam.update_map()
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        # Check that memory usage is reasonable (less than 100MB increase)
        assert memory_increase < 100.0


class TestRobustness:
    """Robustness tests for edge cases and error handling."""
    
    def test_invalid_inputs(self):
        """Test handling of invalid inputs."""
        # Test with invalid grid size
        with pytest.raises((ValueError, TypeError)):
            RobotMappingSystem(grid_size=(-1, -1))
        
        # Test with invalid resolution
        with pytest.raises((ValueError, TypeError)):
            RobotMappingSystem(resolution=-0.1)
    
    def test_boundary_conditions(self):
        """Test boundary conditions."""
        slam = RobotMappingSystem(
            grid_size=(5, 5),
            resolution=0.1,
            robot_position=(0.0, 0.0, 0.0),
            seed=42
        )
        
        # Test movement at boundaries
        slam.move_robot((-10.0, -10.0, 0.0), dt=1.0)
        assert slam.robot_state.x >= 0
        assert slam.robot_state.y >= 0
        
        slam.move_robot((10.0, 10.0, 0.0), dt=1.0)
        assert slam.robot_state.x < slam.grid_size[0] * slam.resolution
        assert slam.robot_state.y < slam.grid_size[1] * slam.resolution
    
    def test_empty_measurements(self):
        """Test handling of empty measurements."""
        slam = RobotMappingSystem(
            grid_size=(10, 10),
            resolution=0.1,
            robot_position=(1.0, 1.0, 0.0),
            seed=42
        )
        
        # Test with empty measurements
        slam.update_map_with_measurements([], SensorType.LIDAR)
        
        # System should handle this gracefully
        assert slam.metrics['map_updates'] >= 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
