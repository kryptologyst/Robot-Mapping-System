"""
SLAM Evaluation Module

This module provides comprehensive evaluation metrics for SLAM systems including:
- Absolute Trajectory Error (ATE)
- Relative Pose Error (RPE)
- Map accuracy metrics
- Loop closure detection evaluation
- Performance benchmarking

Author: AI Assistant
Date: 2024
License: MIT (Research/Education Use Only)
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass
import logging
from pathlib import Path
import json
import time

logger = logging.getLogger(__name__)


@dataclass
class SLAMMetrics:
    """Container for SLAM evaluation metrics."""
    ate_translation: float  # Absolute Trajectory Error (translation)
    ate_rotation: float     # Absolute Trajectory Error (rotation)
    rpe_translation: float  # Relative Pose Error (translation)
    rpe_rotation: float     # Relative Pose Error (rotation)
    map_accuracy: float     # Map accuracy score
    loop_closure_precision: float
    loop_closure_recall: float
    computation_time: float
    memory_usage: float


class SLAMEvaluator:
    """
    Comprehensive SLAM evaluation system.
    
    Provides metrics for trajectory accuracy, map quality, and system performance.
    """
    
    def __init__(self, ground_truth_trajectory: Optional[List[Tuple[float, float, float]]] = None,
                 ground_truth_map: Optional[np.ndarray] = None):
        """
        Initialize SLAM evaluator.
        
        Args:
            ground_truth_trajectory: Ground truth robot trajectory [(x, y, theta), ...]
            ground_truth_map: Ground truth occupancy grid map
        """
        self.ground_truth_trajectory = ground_truth_trajectory
        self.ground_truth_map = ground_truth_map
        self.evaluation_results = {}
        
    def evaluate_trajectory(self, estimated_trajectory: List[Tuple[float, float, float]]) -> Dict[str, float]:
        """
        Evaluate trajectory accuracy using ATE and RPE.
        
        Args:
            estimated_trajectory: Estimated robot trajectory [(x, y, theta), ...]
            
        Returns:
            Dictionary containing trajectory metrics
        """
        if self.ground_truth_trajectory is None:
            logger.warning("No ground truth trajectory provided for evaluation")
            return {}
        
        # Align trajectories using Horn's method
        aligned_gt, aligned_est = self._align_trajectories(
            self.ground_truth_trajectory, estimated_trajectory
        )
        
        # Calculate ATE
        ate_translation = self._calculate_ate_translation(aligned_gt, aligned_est)
        ate_rotation = self._calculate_ate_rotation(aligned_gt, aligned_est)
        
        # Calculate RPE
        rpe_translation, rpe_rotation = self._calculate_rpe(aligned_gt, aligned_est)
        
        return {
            'ate_translation': ate_translation,
            'ate_rotation': ate_rotation,
            'rpe_translation': rpe_translation,
            'rpe_rotation': rpe_rotation
        }
    
    def evaluate_map(self, estimated_map: np.ndarray) -> Dict[str, float]:
        """
        Evaluate map accuracy.
        
        Args:
            estimated_map: Estimated occupancy grid map
            
        Returns:
            Dictionary containing map metrics
        """
        if self.ground_truth_map is None:
            logger.warning("No ground truth map provided for evaluation")
            return {}
        
        # Ensure maps have same dimensions
        if estimated_map.shape != self.ground_truth_map.shape:
            logger.error("Map dimensions don't match ground truth")
            return {}
        
        # Calculate map accuracy metrics
        accuracy = self._calculate_map_accuracy(estimated_map, self.ground_truth_map)
        precision = self._calculate_map_precision(estimated_map, self.ground_truth_map)
        recall = self._calculate_map_recall(estimated_map, self.ground_truth_map)
        
        return {
            'map_accuracy': accuracy,
            'map_precision': precision,
            'map_recall': recall
        }
    
    def evaluate_loop_closure(self, trajectory: List[Tuple[float, float, float]], 
                            loop_closures: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        Evaluate loop closure detection performance.
        
        Args:
            trajectory: Robot trajectory
            loop_closures: List of detected loop closures [(i, j), ...]
            
        Returns:
            Dictionary containing loop closure metrics
        """
        if self.ground_truth_trajectory is None:
            return {}
        
        # Generate ground truth loop closures based on proximity
        gt_loops = self._generate_ground_truth_loops(trajectory)
        
        # Calculate precision and recall
        precision = self._calculate_loop_precision(loop_closures, gt_loops)
        recall = self._calculate_loop_recall(loop_closures, gt_loops)
        
        return {
            'loop_closure_precision': precision,
            'loop_closure_recall': recall
        }
    
    def benchmark_performance(self, computation_times: List[float], 
                           memory_usage: List[float]) -> Dict[str, float]:
        """
        Benchmark computational performance.
        
        Args:
            computation_times: List of computation times per iteration
            memory_usage: List of memory usage per iteration
            
        Returns:
            Dictionary containing performance metrics
        """
        return {
            'avg_computation_time': np.mean(computation_times),
            'max_computation_time': np.max(computation_times),
            'avg_memory_usage': np.mean(memory_usage),
            'max_memory_usage': np.max(memory_usage)
        }
    
    def _align_trajectories(self, gt_traj: List[Tuple[float, float, float]], 
                          est_traj: List[Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray]:
        """Align trajectories using Horn's method."""
        # Convert to numpy arrays
        gt_points = np.array([[p[0], p[1]] for p in gt_traj])
        est_points = np.array([[p[0], p[1]] for p in est_traj])
        
        # Ensure same length
        min_len = min(len(gt_points), len(est_points))
        gt_points = gt_points[:min_len]
        est_points = est_points[:min_len]
        
        # Calculate centroids
        gt_centroid = np.mean(gt_points, axis=0)
        est_centroid = np.mean(est_points, axis=0)
        
        # Center points
        gt_centered = gt_points - gt_centroid
        est_centered = est_points - est_centroid
        
        # Calculate rotation matrix using SVD
        H = est_centered.T @ gt_centered
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        
        # Apply transformation
        aligned_est = (R @ est_centered.T).T + gt_centroid
        
        return gt_points, aligned_est
    
    def _calculate_ate_translation(self, gt_traj: np.ndarray, est_traj: np.ndarray) -> float:
        """Calculate Absolute Trajectory Error for translation."""
        errors = np.linalg.norm(gt_traj - est_traj, axis=1)
        return np.sqrt(np.mean(errors**2))
    
    def _calculate_ate_rotation(self, gt_traj: List[Tuple[float, float, float]], 
                              est_traj: List[Tuple[float, float, float]]) -> float:
        """Calculate Absolute Trajectory Error for rotation."""
        gt_angles = np.array([p[2] for p in gt_traj])
        est_angles = np.array([p[2] for p in est_traj])
        
        # Handle angle wrapping
        angle_diff = np.abs(np.arctan2(np.sin(gt_angles - est_angles), 
                                      np.cos(gt_angles - est_angles)))
        return np.sqrt(np.mean(angle_diff**2))
    
    def _calculate_rpe(self, gt_traj: np.ndarray, est_traj: np.ndarray, 
                      delta: int = 1) -> Tuple[float, float]:
        """Calculate Relative Pose Error."""
        if len(gt_traj) <= delta:
            return 0.0, 0.0
        
        gt_diffs = gt_traj[delta:] - gt_traj[:-delta]
        est_diffs = est_traj[delta:] - est_traj[:-delta]
        
        translation_errors = np.linalg.norm(gt_diffs - est_diffs, axis=1)
        rpe_translation = np.sqrt(np.mean(translation_errors**2))
        
        # For rotation RPE, we'd need orientation differences
        rpe_rotation = 0.0  # Simplified for this implementation
        
        return rpe_translation, rpe_rotation
    
    def _calculate_map_accuracy(self, estimated_map: np.ndarray, 
                               ground_truth_map: np.ndarray) -> float:
        """Calculate map accuracy."""
        # Convert to binary maps
        est_binary = (estimated_map > 0.5).astype(int)
        gt_binary = (ground_truth_map > 0.5).astype(int)
        
        # Calculate accuracy
        correct = np.sum(est_binary == gt_binary)
        total = est_binary.size
        return correct / total
    
    def _calculate_map_precision(self, estimated_map: np.ndarray, 
                                ground_truth_map: np.ndarray) -> float:
        """Calculate map precision."""
        est_binary = (estimated_map > 0.5).astype(int)
        gt_binary = (ground_truth_map > 0.5).astype(int)
        
        true_positives = np.sum((est_binary == 1) & (gt_binary == 1))
        false_positives = np.sum((est_binary == 1) & (gt_binary == 0))
        
        if true_positives + false_positives == 0:
            return 0.0
        
        return true_positives / (true_positives + false_positives)
    
    def _calculate_map_recall(self, estimated_map: np.ndarray, 
                             ground_truth_map: np.ndarray) -> float:
        """Calculate map recall."""
        est_binary = (estimated_map > 0.5).astype(int)
        gt_binary = (ground_truth_map > 0.5).astype(int)
        
        true_positives = np.sum((est_binary == 1) & (gt_binary == 1))
        false_negatives = np.sum((est_binary == 0) & (gt_binary == 1))
        
        if true_positives + false_negatives == 0:
            return 0.0
        
        return true_positives / (true_positives + false_negatives)
    
    def _generate_ground_truth_loops(self, trajectory: List[Tuple[float, float, float]], 
                                    threshold: float = 2.0) -> List[Tuple[int, int]]:
        """Generate ground truth loop closures based on proximity."""
        loops = []
        positions = np.array([[p[0], p[1]] for p in trajectory])
        
        for i in range(len(positions)):
            for j in range(i + 10, len(positions)):  # Minimum loop size
                distance = np.linalg.norm(positions[i] - positions[j])
                if distance < threshold:
                    loops.append((i, j))
        
        return loops
    
    def _calculate_loop_precision(self, detected_loops: List[Tuple[int, int]], 
                                gt_loops: List[Tuple[int, int]]) -> float:
        """Calculate loop closure precision."""
        if not detected_loops:
            return 0.0
        
        true_positives = len(set(detected_loops) & set(gt_loops))
        return true_positives / len(detected_loops)
    
    def _calculate_loop_recall(self, detected_loops: List[Tuple[int, int]], 
                             gt_loops: List[Tuple[int, int]]) -> float:
        """Calculate loop closure recall."""
        if not gt_loops:
            return 0.0
        
        true_positives = len(set(detected_loops) & set(gt_loops))
        return true_positives / len(gt_loops)
    
    def generate_report(self, output_path: str) -> None:
        """Generate comprehensive evaluation report."""
        output_file = Path(output_path) / "evaluation_report.json"
        
        report = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'metrics': self.evaluation_results,
            'summary': self._generate_summary()
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Evaluation report saved to {output_file}")
    
    def _generate_summary(self) -> Dict[str, str]:
        """Generate summary of evaluation results."""
        summary = {}
        
        if 'trajectory' in self.evaluation_results:
            traj_metrics = self.evaluation_results['trajectory']
            summary['trajectory_quality'] = (
                "Excellent" if traj_metrics['ate_translation'] < 0.1 
                else "Good" if traj_metrics['ate_translation'] < 0.5 
                else "Fair" if traj_metrics['ate_translation'] < 1.0 
                else "Poor"
            )
        
        if 'map' in self.evaluation_results:
            map_metrics = self.evaluation_results['map']
            summary['map_quality'] = (
                "Excellent" if map_metrics['map_accuracy'] > 0.9 
                else "Good" if map_metrics['map_accuracy'] > 0.8 
                else "Fair" if map_metrics['map_accuracy'] > 0.7 
                else "Poor"
            )
        
        return summary
