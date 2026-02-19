#!/usr/bin/env python3
"""
SLAM System Demo Script

This script demonstrates the capabilities of the modern SLAM system with:
- Interactive robot movement simulation
- Real-time map building
- Performance metrics tracking
- Visualization and export

Author: AI Assistant
Date: 2024
License: MIT (Research/Education Use Only)
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import argparse
from pathlib import Path
import logging
from typing import List, Tuple, Optional

# Add src to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from slam.mapping_system import RobotMappingSystem, SensorType, SensorConfig
from slam.evaluation import SLAMEvaluator
from slam.visualization import SLAMVisualizer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SLAMDemo:
    """
    Comprehensive SLAM system demonstration.
    
    This class provides a complete demonstration of the SLAM system capabilities
    including simulation, evaluation, and visualization.
    """
    
    def __init__(self, config: Optional[dict] = None):
        """
        Initialize SLAM demo.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or self._default_config()
        self.setup_demo()
        
    def _default_config(self) -> dict:
        """Get default configuration."""
        return {
            'grid_size': (100, 100),
            'resolution': 0.1,
            'robot_position': (5.0, 5.0, 0.0),
            'num_steps': 100,
            'save_results': True,
            'output_dir': 'demo_output',
            'seed': 42
        }
    
    def setup_demo(self):
        """Setup the demo environment."""
        # Set random seed for reproducibility
        np.random.seed(self.config['seed'])
        
        # Create output directory
        self.output_dir = Path(self.config['output_dir'])
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize SLAM system
        sensor_configs = [
            SensorConfig(SensorType.LIDAR, range_max=5.0, noise_std=0.05),
            SensorConfig(SensorType.IMU, noise_std=0.01)
        ]
        
        self.slam_system = RobotMappingSystem(
            grid_size=self.config['grid_size'],
            resolution=self.config['resolution'],
            robot_position=self.config['robot_position'],
            sensor_configs=sensor_configs,
            seed=self.config['seed']
        )
        
        # Initialize evaluator and visualizer
        self.evaluator = SLAMEvaluator()
        self.visualizer = SLAMVisualizer()
        
        # Performance tracking
        self.performance_data = {
            'computation_times': [],
            'map_updates': [],
            'trajectory_length': []
        }
        
        logger.info("SLAM Demo initialized successfully")
    
    def run_simulation(self, interactive: bool = False):
        """
        Run the SLAM simulation.
        
        Args:
            interactive: Whether to run in interactive mode
        """
        logger.info(f"Starting SLAM simulation for {self.config['num_steps']} steps")
        
        start_time = time.time()
        
        for step in range(self.config['num_steps']):
            step_start = time.time()
            
            # Generate movement command
            if interactive:
                vx, vy, omega = self._get_interactive_command()
            else:
                vx, vy, omega = self._generate_random_command()
            
            # Move robot
            self.slam_system.move_robot((vx, vy, omega), dt=0.1)
            
            # Update map
            self.slam_system.update_map()
            
            # Track performance
            step_time = time.time() - step_start
            self.performance_data['computation_times'].append(step_time)
            self.performance_data['map_updates'].append(self.slam_system.metrics['map_updates'])
            self.performance_data['trajectory_length'].append(len(self.slam_system.trajectory))
            
            # Visualize every 10 steps
            if step % 10 == 0:
                self._visualize_step(step)
                logger.info(f"Step {step}/{self.config['num_steps']} completed")
            
            # Interactive mode pause
            if interactive and step % 20 == 0:
                input("Press Enter to continue...")
        
        total_time = time.time() - start_time
        logger.info(f"Simulation completed in {total_time:.2f} seconds")
    
    def _generate_random_command(self) -> Tuple[float, float, float]:
        """Generate random movement command."""
        vx = np.random.uniform(-0.5, 0.5)
        vy = np.random.uniform(-0.5, 0.5)
        omega = np.random.uniform(-0.3, 0.3)
        return vx, vy, omega
    
    def _get_interactive_command(self) -> Tuple[float, float, float]:
        """Get movement command from user input."""
        print("\nMovement Commands:")
        print("1. Forward")
        print("2. Backward")
        print("3. Left")
        print("4. Right")
        print("5. Turn Left")
        print("6. Turn Right")
        print("7. Random")
        
        choice = input("Enter choice (1-7): ").strip()
        
        commands = {
            '1': (0.2, 0.0, 0.0),   # Forward
            '2': (-0.2, 0.0, 0.0),  # Backward
            '3': (0.0, 0.2, 0.0),   # Left
            '4': (0.0, -0.2, 0.0),  # Right
            '5': (0.0, 0.0, 0.2),   # Turn Left
            '6': (0.0, 0.0, -0.2),  # Turn Right
            '7': self._generate_random_command()  # Random
        }
        
        return commands.get(choice, (0.0, 0.0, 0.0))
    
    def _visualize_step(self, step: int):
        """Visualize current state."""
        try:
            # Plot current map
            save_path = self.output_dir / f"map_step_{step:03d}.png"
            self.slam_system.plot_map(save_path=str(save_path))
            
            # Print current metrics
            metrics = self.slam_system.metrics
            robot_state = self.slam_system.robot_state
            
            print(f"\n--- Step {step} Metrics ---")
            print(f"Robot Position: ({robot_state.x:.2f}, {robot_state.y:.2f})")
            print(f"Robot Orientation: {np.degrees(robot_state.theta):.1f}°")
            print(f"Map Updates: {metrics['map_updates']}")
            print(f"Total Distance: {metrics['total_distance']:.2f} m")
            print(f"Computation Time: {metrics['computation_time']:.3f} s")
            
        except Exception as e:
            logger.error(f"Error in visualization: {e}")
    
    def evaluate_performance(self):
        """Evaluate SLAM performance."""
        logger.info("Evaluating SLAM performance...")
        
        # Extract trajectory
        trajectory = [(pos.x, pos.y, pos.theta) for pos in self.slam_system.trajectory]
        
        # Evaluate trajectory (if ground truth available)
        if hasattr(self.evaluator, 'ground_truth_trajectory') and self.evaluator.ground_truth_trajectory:
            traj_metrics = self.evaluator.evaluate_trajectory(trajectory)
            logger.info(f"Trajectory Evaluation: {traj_metrics}")
        
        # Evaluate map
        map_metrics = self.evaluator.evaluate_map(self.slam_system.occupancy_grid.grid)
        logger.info(f"Map Evaluation: {map_metrics}")
        
        # Performance metrics
        avg_computation_time = np.mean(self.performance_data['computation_times'])
        max_computation_time = np.max(self.performance_data['computation_times'])
        
        logger.info(f"Average Computation Time: {avg_computation_time:.3f} s")
        logger.info(f"Maximum Computation Time: {max_computation_time:.3f} s")
        logger.info(f"Total Map Updates: {self.slam_system.metrics['map_updates']}")
        logger.info(f"Total Distance Traveled: {self.slam_system.metrics['total_distance']:.2f} m")
    
    def create_final_visualization(self):
        """Create comprehensive final visualization."""
        logger.info("Creating final visualization...")
        
        try:
            # Create comprehensive plot
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # Map visualization
            im = axes[0, 0].imshow(self.slam_system.occupancy_grid.grid, 
                                 cmap='RdYlBu_r', origin='lower')
            axes[0, 0].set_title('Final Occupancy Grid Map')
            axes[0, 0].set_xlabel('X (cells)')
            axes[0, 0].set_ylabel('Y (cells)')
            
            # Plot trajectory
            trajectory = self.slam_system.trajectory
            if len(trajectory) > 1:
                traj_x = [pos.x for pos in trajectory]
                traj_y = [pos.y for pos in trajectory]
                axes[0, 0].plot(traj_x, traj_y, 'b-', linewidth=2, alpha=0.7, label='Trajectory')
                axes[0, 0].scatter(traj_x[0], traj_y[0], color='green', s=100, marker='o', label='Start')
                axes[0, 0].scatter(traj_x[-1], traj_y[-1], color='red', s=100, marker='s', label='End')
                axes[0, 0].legend()
            
            # Performance metrics
            axes[0, 1].plot(self.performance_data['computation_times'])
            axes[0, 1].set_title('Computation Time per Step')
            axes[0, 1].set_xlabel('Step')
            axes[0, 1].set_ylabel('Time (s)')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Map updates
            axes[1, 0].plot(self.performance_data['map_updates'])
            axes[1, 0].set_title('Cumulative Map Updates')
            axes[1, 0].set_xlabel('Step')
            axes[1, 0].set_ylabel('Map Updates')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Trajectory length
            axes[1, 1].plot(self.performance_data['trajectory_length'])
            axes[1, 1].set_title('Trajectory Length')
            axes[1, 1].set_xlabel('Step')
            axes[1, 1].set_ylabel('Trajectory Points')
            axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save final plot
            final_plot_path = self.output_dir / "final_visualization.png"
            plt.savefig(final_plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"Final visualization saved to {final_plot_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating final visualization: {e}")
    
    def save_results(self):
        """Save all results to files."""
        if not self.config['save_results']:
            return
        
        logger.info("Saving results...")
        
        try:
            # Save SLAM data
            self.slam_system.save_data(str(self.output_dir))
            
            # Save performance data
            import json
            with open(self.output_dir / "performance_data.json", 'w') as f:
                json.dump(self.performance_data, f, indent=2)
            
            # Save configuration
            with open(self.output_dir / "config.json", 'w') as f:
                json.dump(self.config, f, indent=2)
            
            logger.info(f"Results saved to {self.output_dir}")
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")
    
    def run_complete_demo(self, interactive: bool = False):
        """Run the complete SLAM demonstration."""
        logger.info("Starting complete SLAM demonstration...")
        
        try:
            # Run simulation
            self.run_simulation(interactive=interactive)
            
            # Evaluate performance
            self.evaluate_performance()
            
            # Create final visualization
            self.create_final_visualization()
            
            # Save results
            self.save_results()
            
            logger.info("SLAM demonstration completed successfully!")
            
        except KeyboardInterrupt:
            logger.info("Demo interrupted by user")
        except Exception as e:
            logger.error(f"Error in demo: {e}")


def main():
    """Main function for SLAM demo."""
    parser = argparse.ArgumentParser(description='SLAM System Demo')
    parser.add_argument('--steps', type=int, default=100, help='Number of simulation steps')
    parser.add_argument('--interactive', action='store_true', help='Run in interactive mode')
    parser.add_argument('--output-dir', type=str, default='demo_output', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--grid-size', type=int, nargs=2, default=[100, 100], help='Grid size')
    parser.add_argument('--resolution', type=float, default=0.1, help='Map resolution')
    
    args = parser.parse_args()
    
    # Create configuration
    config = {
        'grid_size': tuple(args.grid_size),
        'resolution': args.resolution,
        'robot_position': (5.0, 5.0, 0.0),
        'num_steps': args.steps,
        'save_results': True,
        'output_dir': args.output_dir,
        'seed': args.seed
    }
    
    # Create and run demo
    demo = SLAMDemo(config)
    demo.run_complete_demo(interactive=args.interactive)


if __name__ == '__main__':
    main()
