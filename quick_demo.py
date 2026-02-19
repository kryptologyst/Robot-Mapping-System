#!/usr/bin/env python3
"""
Quick Start Demo for Robot Mapping System

This script provides a quick demonstration of the modern SLAM system
with minimal setup required.

Author: AI Assistant
Date: 2024
License: MIT (Research/Education Use Only)
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from slam.mapping_system import RobotMappingSystem, SensorType, SensorConfig


def quick_demo():
    """Run a quick demonstration of the SLAM system."""
    print("🤖 Robot Mapping System - Quick Demo")
    print("=" * 50)
    
    # Initialize SLAM system
    print("Initializing SLAM system...")
    slam = RobotMappingSystem(
        grid_size=(50, 50),
        resolution=0.1,
        robot_position=(2.5, 2.5, 0.0),
        seed=42
    )
    
    print(f"Grid size: {slam.grid_size}")
    print(f"Resolution: {slam.resolution} m/cell")
    print(f"Initial position: ({slam.robot_state.x:.1f}, {slam.robot_state.y:.1f})")
    
    # Run simulation
    print("\nRunning simulation...")
    num_steps = 30
    
    for step in range(num_steps):
        # Generate movement command
        vx = np.random.uniform(-0.3, 0.3)
        vy = np.random.uniform(-0.3, 0.3)
        omega = np.random.uniform(-0.2, 0.2)
        
        # Move robot
        slam.move_robot((vx, vy, omega), dt=0.1)
        
        # Update map
        slam.update_map()
        
        # Print progress
        if step % 10 == 0:
            print(f"Step {step}/{num_steps} - Position: ({slam.robot_state.x:.2f}, {slam.robot_state.y:.2f})")
    
    # Display results
    print("\nSimulation completed!")
    print(f"Final position: ({slam.robot_state.x:.2f}, {slam.robot_state.y:.2f})")
    print(f"Total distance traveled: {slam.metrics['total_distance']:.2f} m")
    print(f"Map updates: {slam.metrics['map_updates']}")
    print(f"Trajectory points: {len(slam.trajectory)}")
    
    # Create visualization
    print("\nCreating visualization...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot map
    im = ax1.imshow(slam.occupancy_grid.grid, cmap='RdYlBu_r', origin='lower')
    ax1.set_title('Occupancy Grid Map')
    ax1.set_xlabel('X (cells)')
    ax1.set_ylabel('Y (cells)')
    
    # Plot trajectory
    traj_x = [pos.x for pos in slam.trajectory]
    traj_y = [pos.y for pos in slam.trajectory]
    ax1.plot(traj_x, traj_y, 'b-', linewidth=2, alpha=0.7, label='Trajectory')
    ax1.scatter(traj_x[0], traj_y[0], color='green', s=100, marker='o', label='Start')
    ax1.scatter(traj_x[-1], traj_y[-1], color='red', s=100, marker='s', label='End')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot metrics
    ax2.text(0.1, 0.9, f"Map Updates: {slam.metrics['map_updates']}", 
            transform=ax2.transAxes, fontsize=12)
    ax2.text(0.1, 0.8, f"Total Distance: {slam.metrics['total_distance']:.2f} m", 
            transform=ax2.transAxes, fontsize=12)
    ax2.text(0.1, 0.7, f"Computation Time: {slam.metrics['computation_time']:.3f} s", 
            transform=ax2.transAxes, fontsize=12)
    ax2.text(0.1, 0.6, f"Trajectory Points: {len(slam.trajectory)}", 
            transform=ax2.transAxes, fontsize=12)
    ax2.text(0.1, 0.5, f"Robot Position: ({slam.robot_state.x:.2f}, {slam.robot_state.y:.2f})", 
            transform=ax2.transAxes, fontsize=12)
    ax2.text(0.1, 0.4, f"Robot Orientation: {np.degrees(slam.robot_state.theta):.1f}°", 
            transform=ax2.transAxes, fontsize=12)
    
    ax2.set_title('System Metrics')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("\n✅ Demo completed successfully!")
    print("\nNext steps:")
    print("- Run 'python scripts/demo.py --interactive' for interactive demo")
    print("- Run 'streamlit run src/slam/visualization.py' for web interface")
    print("- Check README.md for full documentation")


if __name__ == '__main__':
    try:
        quick_demo()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user")
    except Exception as e:
        print(f"\nError in demo: {e}")
        print("Please check your installation and try again")
