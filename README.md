# Robot Mapping System

A comprehensive Simultaneous Localization and Mapping (SLAM) system designed for robotics research and education. This project provides a modern, production-ready implementation with ROS 2 integration, multiple sensor support, and extensive evaluation capabilities.

## ⚠️ IMPORTANT DISCLAIMER

**THIS SOFTWARE IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY**

- **NOT FOR REAL-WORLD DEPLOYMENT**: This system has not been tested on real hardware and should not be used in production environments without expert review and extensive safety testing.
- **NO WARRANTY**: The software is provided "as is" without any warranty of any kind.
- **SAFETY FIRST**: Always implement proper safety measures, emergency stops, and hardware limits when working with real robots.
- **SIMULATION ONLY**: Use only in simulation environments unless you have proper safety certifications and expert review.

## Features

### Core SLAM Capabilities
- **Multiple SLAM Algorithms**: EKF-SLAM, FastSLAM, and Graph-SLAM implementations
- **Multi-Sensor Fusion**: LiDAR, IMU, wheel odometry, and camera support
- **Occupancy Grid Mapping**: High-resolution grid-based environment representation
- **Loop Closure Detection**: Automatic loop closure detection and correction
- **Real-time Processing**: Optimized for real-time performance

### Modern Robotics Stack
- **ROS 2 Integration**: Full ROS 2 Humble/Iron compatibility
- **TF2 Support**: Proper coordinate frame management
- **RViz2 Visualization**: Real-time visualization with custom markers
- **Launch System**: Comprehensive launch file system
- **Parameter Server**: YAML-based configuration management

### Evaluation & Analysis
- **Comprehensive Metrics**: ATE, RPE, map accuracy, loop closure precision/recall
- **Performance Benchmarking**: Computation time, memory usage, throughput analysis
- **Visualization Tools**: Interactive plots, animations, and demos
- **Export Capabilities**: Data export in multiple formats

### Safety & Reliability
- **Safety Guardrails**: Velocity limits, emergency stops, dry-run mode
- **Deterministic Seeding**: Reproducible results for research
- **Error Handling**: Comprehensive error handling and logging
- **Type Safety**: Full type hints and static analysis support

## Installation

### Prerequisites

- **Python 3.10+**
- **ROS 2 Humble/Iron** (for ROS 2 features)
- **Ubuntu 22.04+** (recommended)

### Quick Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Robot-Mapping-System.git
cd Robot-Mapping-System

# Install dependencies
pip install -e ".[dev,simulation]"

# For ROS 2 integration (optional)
sudo apt install ros-humble-desktop
source /opt/ros/humble/setup.bash
```

### Development Installation

```bash
# Install with all optional dependencies
pip install -e ".[dev,simulation,advanced]"

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/
```

## Quick Start

### Basic Usage (Python)

```python
from src.slam.mapping_system import RobotMappingSystem, SensorType, SensorConfig

# Initialize SLAM system
slam = RobotMappingSystem(
    grid_size=(100, 100),
    resolution=0.1,
    robot_position=(5.0, 5.0, 0.0),
    seed=42
)

# Simulate robot movement and mapping
for step in range(50):
    # Move robot
    slam.move_robot((0.1, 0.0, 0.05), dt=0.1)
    
    # Update map
    slam.update_map()
    
    # Visualize every 10 steps
    if step % 10 == 0:
        slam.plot_map()
```

### ROS 2 Usage

```bash
# Launch SLAM system
ros2 launch robot_mapping_slam slam.launch.xml

# In another terminal, publish velocity commands
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist "linear: {x: 0.1, y: 0.0, z: 0.0}
angular: {x: 0.0, y: 0.0, z: 0.05}"

# Visualize in RViz2
ros2 run rviz2 rviz2
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run src/slam/visualization.py
```

## Project Structure

```
robot-mapping-slam/
├── src/slam/                    # Core SLAM implementation
│   ├── mapping_system.py        # Main SLAM system
│   ├── evaluation.py            # Evaluation metrics
│   └── visualization.py        # Visualization tools
├── scripts/                     # ROS 2 nodes
│   ├── slam_node.py            # Main SLAM node
│   ├── visualization_node.py   # Visualization node
│   └── evaluation_node.py      # Evaluation node
├── launch/                      # ROS 2 launch files
│   └── slam.launch.xml         # Main launch file
├── config/                      # Configuration files
│   └── slam_config.yaml       # SLAM parameters
├── robots/                      # Robot descriptions
│   ├── urdf/                   # URDF files
│   └── meshes/                 # 3D meshes
├── tests/                       # Test suite
├── notebooks/                   # Jupyter notebooks
├── assets/                      # Generated artifacts
└── docs/                        # Documentation
```

## Configuration

The system is configured via YAML files. Key parameters:

```yaml
# Map Configuration
map:
  grid_size: [200, 200]    # Grid dimensions
  resolution: 0.05         # Meters per cell

# Sensor Configuration
sensors:
  lidar:
    range_max: 10.0        # Maximum range
    noise_std: 0.05       # Noise level
    update_rate: 10.0     # Update frequency

# SLAM Algorithm
slam:
  algorithm: "ekf"         # Algorithm type
  loop_closure_threshold: 2.0
```

## Evaluation Metrics

### Trajectory Accuracy
- **ATE (Absolute Trajectory Error)**: Translation and rotation errors
- **RPE (Relative Pose Error)**: Relative motion accuracy
- **Drift Analysis**: Long-term trajectory drift

### Map Quality
- **Map Accuracy**: Overall map correctness
- **Precision/Recall**: Obstacle detection performance
- **Completeness**: Map coverage analysis

### System Performance
- **Computation Time**: Real-time performance metrics
- **Memory Usage**: Resource utilization
- **Loop Closure**: Detection precision and recall

### Example Evaluation

```python
from src.slam.evaluation import SLAMEvaluator

# Initialize evaluator with ground truth
evaluator = SLAMEvaluator(ground_truth_trajectory=gt_traj)

# Evaluate trajectory
traj_metrics = evaluator.evaluate_trajectory(estimated_trajectory)
print(f"ATE Translation: {traj_metrics['ate_translation']:.3f} m")
print(f"ATE Rotation: {traj_metrics['ate_rotation']:.3f} rad")

# Evaluate map
map_metrics = evaluator.evaluate_map(estimated_map)
print(f"Map Accuracy: {map_metrics['map_accuracy']:.3f}")
```

## Visualization

### Real-time Visualization
- **RViz2 Integration**: Live map, trajectory, and robot state
- **Custom Markers**: Obstacles, robot position, sensor data
- **Interactive Controls**: Parameter adjustment and debugging

### Offline Analysis
- **Matplotlib Plots**: High-quality publication-ready figures
- **Plotly Interactive**: Web-based interactive visualizations
- **Animation Support**: GIF/MP4 generation for presentations

### Web Interface
- **Streamlit Demo**: Interactive web-based demonstration
- **Real-time Updates**: Live parameter adjustment
- **Export Capabilities**: Save plots and data

## Advanced Features

### Multi-Sensor Fusion
```python
# Configure multiple sensors
sensor_configs = [
    SensorConfig(SensorType.LIDAR, range_max=5.0),
    SensorConfig(SensorType.IMU, noise_std=0.01),
    SensorConfig(SensorType.WHEEL_ODOMETRY, noise_std=0.02)
]

slam = RobotMappingSystem(sensor_configs=sensor_configs)
```

### Custom SLAM Algorithms
```python
# Implement custom SLAM algorithm
class CustomSLAM(RobotMappingSystem):
    def update_map_with_measurements(self, measurements, sensor_type):
        # Custom implementation
        super().update_map_with_measurements(measurements, sensor_type)
```

### Performance Optimization
- **Parallel Processing**: Multi-threaded sensor processing
- **Memory Management**: Efficient data structures
- **Caching**: Optimized computation caching

## Safety Features

### Built-in Safety Measures
- **Velocity Limits**: Configurable maximum velocities
- **Emergency Stops**: Automatic stop on collision detection
- **Dry-run Mode**: Simulation-only mode for testing
- **Guardrails**: Multiple safety checks and warnings

### Safety Configuration
```yaml
safety:
  enable_guardrails: true
  max_velocity_limit: 2.0      # m/s
  emergency_stop_distance: 0.5  # m
  enable_dry_run: true
```

## Testing

### Unit Tests
```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/unit/              # Unit tests
pytest tests/integration/       # Integration tests
pytest -m "not slow"           # Skip slow tests
```

### Performance Tests
```bash
# Benchmark performance
pytest tests/performance/ --benchmark-only
```

### Code Quality
```bash
# Linting
ruff check src/
black --check src/

# Type checking
mypy src/
```

## Contributing

### Development Setup
1. Fork the repository
2. Create a feature branch
3. Install development dependencies
4. Make changes with tests
5. Run quality checks
6. Submit a pull request

### Code Standards
- **Type Hints**: All functions must have type hints
- **Documentation**: Google-style docstrings required
- **Testing**: Comprehensive test coverage
- **Formatting**: Black + Ruff formatting

## Citation

If you use this software in your research, please cite:

```bibtex
@software{robot_mapping_slam,
  title={Robot Mapping System},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Robot-Mapping-System},
  license={MIT}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- ROS 2 community for the excellent robotics framework
- OpenSLAM community for algorithm implementations
- Contributors and testers who helped improve the system

---

**Remember**: This software is for research and education only. Always prioritize safety when working with real robots!
# Robot-Mapping-System
