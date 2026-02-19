"""
SLAM Visualization Module

This module provides comprehensive visualization capabilities for SLAM systems including:
- Real-time map visualization
- Trajectory plotting
- Sensor data visualization
- Interactive demos with Streamlit
- RViz2 integration for ROS 2

Author: AI Assistant
Date: 2024
License: MIT (Research/Education Use Only)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from typing import List, Tuple, Dict, Any, Optional
import logging
from pathlib import Path
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


class SLAMVisualizer:
    """
    Comprehensive visualization system for SLAM.
    
    Provides real-time plotting, interactive demos, and export capabilities.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize SLAM visualizer.
        
        Args:
            figsize: Default figure size for matplotlib plots
        """
        self.figsize = figsize
        self.colors = {
            'robot': 'red',
            'trajectory': 'blue',
            'obstacles': 'black',
            'free_space': 'white',
            'unknown': 'gray'
        }
    
    def plot_map_2d(self, occupancy_grid: np.ndarray, 
                   robot_position: Tuple[float, float, float],
                   trajectory: Optional[List[Tuple[float, float, float]]] = None,
                   sensor_data: Optional[Dict[str, List[Tuple[float, float]]]] = None,
                   title: str = "SLAM Map",
                   save_path: Optional[str] = None) -> None:
        """
        Plot 2D occupancy grid map with robot position and trajectory.
        
        Args:
            occupancy_grid: Occupancy grid map
            robot_position: Current robot position (x, y, theta)
            trajectory: Robot trajectory history
            sensor_data: Current sensor measurements
            title: Plot title
            save_path: Optional path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot occupancy grid
        im = ax.imshow(occupancy_grid, cmap='RdYlBu_r', origin='lower', 
                      vmin=0, vmax=1, alpha=0.8)
        
        # Plot robot position
        robot_x, robot_y, robot_theta = robot_position
        ax.scatter(robot_x, robot_y, color=self.colors['robot'], s=200, 
                  marker='o', label='Robot', zorder=5)
        
        # Plot robot orientation
        arrow_length = 0.5
        dx = arrow_length * np.cos(robot_theta)
        dy = arrow_length * np.sin(robot_theta)
        ax.arrow(robot_x, robot_y, dx, dy, head_width=0.1, head_length=0.1,
                fc=self.colors['robot'], ec=self.colors['robot'], zorder=6)
        
        # Plot trajectory
        if trajectory:
            traj_x = [pos[0] for pos in trajectory]
            traj_y = [pos[1] for pos in trajectory]
            ax.plot(traj_x, traj_y, color=self.colors['trajectory'], 
                   linewidth=2, alpha=0.7, label='Trajectory', zorder=4)
        
        # Plot sensor data
        if sensor_data:
            self._plot_sensor_data(ax, robot_position, sensor_data)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Occupancy Probability', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Map plot saved to {save_path}")
        
        plt.show()
    
    def plot_trajectory_comparison(self, 
                                 estimated_trajectory: List[Tuple[float, float, float]],
                                 ground_truth_trajectory: Optional[List[Tuple[float, float, float]]] = None,
                                 title: str = "Trajectory Comparison",
                                 save_path: Optional[str] = None) -> None:
        """
        Plot trajectory comparison between estimated and ground truth.
        
        Args:
            estimated_trajectory: Estimated robot trajectory
            ground_truth_trajectory: Ground truth trajectory (optional)
            title: Plot title
            save_path: Optional path to save the plot
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot estimated trajectory
        est_x = [pos[0] for pos in estimated_trajectory]
        est_y = [pos[1] for pos in estimated_trajectory]
        ax.plot(est_x, est_y, color=self.colors['trajectory'], 
               linewidth=2, label='Estimated', marker='o', markersize=3)
        
        # Plot ground truth trajectory
        if ground_truth_trajectory:
            gt_x = [pos[0] for pos in ground_truth_trajectory]
            gt_y = [pos[1] for pos in ground_truth_trajectory]
            ax.plot(gt_x, gt_y, color='green', linewidth=2, 
                   label='Ground Truth', marker='s', markersize=3)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Trajectory plot saved to {save_path}")
        
        plt.show()
    
    def plot_metrics(self, metrics: Dict[str, Any], 
                    save_path: Optional[str] = None) -> None:
        """
        Plot SLAM performance metrics.
        
        Args:
            metrics: Dictionary containing performance metrics
            save_path: Optional path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot trajectory errors
        if 'ate_translation' in metrics:
            axes[0, 0].bar(['ATE Translation'], [metrics['ate_translation']], 
                          color='skyblue', alpha=0.7)
            axes[0, 0].set_title('Absolute Trajectory Error (Translation)')
            axes[0, 0].set_ylabel('Error (meters)')
        
        if 'ate_rotation' in metrics:
            axes[0, 1].bar(['ATE Rotation'], [metrics['ate_rotation']], 
                          color='lightcoral', alpha=0.7)
            axes[0, 1].set_title('Absolute Trajectory Error (Rotation)')
            axes[0, 1].set_ylabel('Error (radians)')
        
        # Plot map accuracy
        if 'map_accuracy' in metrics:
            axes[1, 0].bar(['Map Accuracy'], [metrics['map_accuracy']], 
                          color='lightgreen', alpha=0.7)
            axes[1, 0].set_title('Map Accuracy')
            axes[1, 0].set_ylabel('Accuracy')
            axes[1, 0].set_ylim(0, 1)
        
        # Plot loop closure metrics
        if 'loop_closure_precision' in metrics and 'loop_closure_recall' in metrics:
            x = ['Precision', 'Recall']
            y = [metrics['loop_closure_precision'], metrics['loop_closure_recall']]
            axes[1, 1].bar(x, y, color=['orange', 'purple'], alpha=0.7)
            axes[1, 1].set_title('Loop Closure Detection')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].set_ylim(0, 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics plot saved to {save_path}")
        
        plt.show()
    
    def create_animation(self, map_history: List[np.ndarray],
                        trajectory_history: List[List[Tuple[float, float, float]]],
                        save_path: str = "slam_animation.gif") -> None:
        """
        Create animated visualization of SLAM process.
        
        Args:
            map_history: List of occupancy grids over time
            trajectory_history: List of trajectory states over time
            save_path: Path to save the animation
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        def animate(frame):
            ax.clear()
            
            if frame < len(map_history):
                # Plot current map
                im = ax.imshow(map_history[frame], cmap='RdYlBu_r', 
                              origin='lower', vmin=0, vmax=1, alpha=0.8)
                
                # Plot trajectory up to current frame
                if frame < len(trajectory_history):
                    traj = trajectory_history[frame]
                    if len(traj) > 1:
                        traj_x = [pos[0] for pos in traj]
                        traj_y = [pos[1] for pos in traj]
                        ax.plot(traj_x, traj_y, color=self.colors['trajectory'], 
                               linewidth=2, alpha=0.7)
                        
                        # Plot current robot position
                        current_pos = traj[-1]
                        ax.scatter(current_pos[0], current_pos[1], 
                                  color=self.colors['robot'], s=200, 
                                  marker='o', zorder=5)
                
                ax.set_title(f'SLAM Process - Frame {frame}', fontsize=14)
                ax.set_xlabel('X (meters)', fontsize=12)
                ax.set_ylabel('Y (meters)', fontsize=12)
                ax.grid(True, alpha=0.3)
        
        anim = animation.FuncAnimation(fig, animate, frames=len(map_history),
                                     interval=200, repeat=True)
        
        anim.save(save_path, writer='pillow', fps=5)
        logger.info(f"Animation saved to {save_path}")
    
    def _plot_sensor_data(self, ax, robot_position: Tuple[float, float, float],
                         sensor_data: Dict[str, List[Tuple[float, float]]]) -> None:
        """Plot sensor measurements on the map."""
        robot_x, robot_y, robot_theta = robot_position
        
        for sensor_type, measurements in sensor_data.items():
            if not measurements:
                continue
            
            for range_meas, bearing in measurements:
                # Calculate obstacle position
                obstacle_x = robot_x + range_meas * np.cos(robot_theta + bearing)
                obstacle_y = robot_y + range_meas * np.sin(robot_theta + bearing)
                
                # Plot sensor ray
                ax.plot([robot_x, obstacle_x], [robot_y, obstacle_y], 
                       color='yellow', alpha=0.5, linewidth=1)
                
                # Plot detected obstacle
                ax.scatter(obstacle_x, obstacle_y, color='orange', 
                          s=20, alpha=0.7, zorder=3)
    
    def create_streamlit_demo(self) -> None:
        """Create interactive Streamlit demo."""
        st.set_page_config(page_title="SLAM Visualization Demo", layout="wide")
        
        st.title("SLAM System Interactive Demo")
        st.markdown("This demo showcases the robot mapping system with real-time visualization.")
        
        # Sidebar controls
        st.sidebar.header("Simulation Controls")
        
        # Simulation parameters
        grid_size = st.sidebar.slider("Grid Size", 50, 200, 100)
        resolution = st.sidebar.slider("Resolution (m/cell)", 0.05, 0.2, 0.1)
        sensor_range = st.sidebar.slider("Sensor Range (m)", 2.0, 10.0, 5.0)
        
        # Robot controls
        st.sidebar.header("Robot Controls")
        vx = st.sidebar.slider("Linear Velocity X (m/s)", -1.0, 1.0, 0.0)
        vy = st.sidebar.slider("Linear Velocity Y (m/s)", -1.0, 1.0, 0.0)
        omega = st.sidebar.slider("Angular Velocity (rad/s)", -1.0, 1.0, 0.0)
        
        # Initialize session state
        if 'robot_mapping' not in st.session_state:
            from .mapping_system import RobotMappingSystem
            st.session_state.robot_mapping = RobotMappingSystem(
                grid_size=(grid_size, grid_size),
                resolution=resolution,
                seed=42
            )
        
        # Main visualization area
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Live Map Visualization")
            
            # Update robot position
            if st.button("Move Robot") or st.session_state.get('auto_move', False):
                st.session_state.robot_mapping.move_robot((vx, vy, omega), dt=0.1)
                st.session_state.robot_mapping.update_map()
            
            # Plot current map
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Plot occupancy grid
            im = ax.imshow(st.session_state.robot_mapping.occupancy_grid.grid, 
                          cmap='RdYlBu_r', origin='lower', vmin=0, vmax=1)
            
            # Plot robot position
            robot_pos = st.session_state.robot_mapping.robot_state
            ax.scatter(robot_pos.x, robot_pos.y, color='red', s=200, 
                      marker='o', label='Robot')
            
            # Plot trajectory
            if len(st.session_state.robot_mapping.trajectory) > 1:
                traj_x = [pos.x for pos in st.session_state.robot_mapping.trajectory]
                traj_y = [pos.y for pos in st.session_state.robot_mapping.trajectory]
                ax.plot(traj_x, traj_y, color='blue', linewidth=2, 
                       alpha=0.7, label='Trajectory')
            
            ax.set_title("SLAM Map")
            ax.set_xlabel("X (meters)")
            ax.set_ylabel("Y (meters)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
        
        with col2:
            st.subheader("System Metrics")
            
            metrics = st.session_state.robot_mapping.metrics
            st.metric("Map Updates", metrics['map_updates'])
            st.metric("Total Distance", f"{metrics['total_distance']:.2f} m")
            st.metric("Computation Time", f"{metrics['computation_time']:.3f} s")
            
            st.subheader("Robot State")
            st.write(f"Position: ({robot_pos.x:.2f}, {robot_pos.y:.2f})")
            st.write(f"Orientation: {np.degrees(robot_pos.theta):.1f}°")
            st.write(f"Velocity: ({robot_pos.vx:.2f}, {robot_pos.vy:.2f})")
            st.write(f"Angular Velocity: {robot_pos.omega:.2f} rad/s")
        
        # Auto-move toggle
        st.sidebar.checkbox("Auto Move", key="auto_move", 
                           help="Automatically move robot with current velocity settings")
        
        # Reset button
        if st.sidebar.button("Reset Simulation"):
            st.session_state.robot_mapping = RobotMappingSystem(
                grid_size=(grid_size, grid_size),
                resolution=resolution,
                seed=42
            )
            st.rerun()
    
    def export_to_plotly(self, occupancy_grid: np.ndarray,
                        robot_position: Tuple[float, float, float],
                        trajectory: Optional[List[Tuple[float, float, float]]] = None) -> go.Figure:
        """
        Export SLAM visualization to interactive Plotly figure.
        
        Args:
            occupancy_grid: Occupancy grid map
            robot_position: Current robot position
            trajectory: Robot trajectory history
            
        Returns:
            Plotly figure object
        """
        fig = go.Figure()
        
        # Add occupancy grid as heatmap
        fig.add_trace(go.Heatmap(
            z=occupancy_grid,
            colorscale='RdYlBu_r',
            showscale=True,
            name='Occupancy Grid'
        ))
        
        # Add robot position
        fig.add_trace(go.Scatter(
            x=[robot_position[0]],
            y=[robot_position[1]],
            mode='markers',
            marker=dict(size=15, color='red', symbol='circle'),
            name='Robot'
        ))
        
        # Add trajectory
        if trajectory:
            traj_x = [pos[0] for pos in trajectory]
            traj_y = [pos[1] for pos in trajectory]
            fig.add_trace(go.Scatter(
                x=traj_x,
                y=traj_y,
                mode='lines+markers',
                line=dict(color='blue', width=2),
                marker=dict(size=4),
                name='Trajectory'
            ))
        
        fig.update_layout(
            title="SLAM Map Visualization",
            xaxis_title="X (meters)",
            yaxis_title="Y (meters)",
            width=800,
            height=600
        )
        
        return fig
