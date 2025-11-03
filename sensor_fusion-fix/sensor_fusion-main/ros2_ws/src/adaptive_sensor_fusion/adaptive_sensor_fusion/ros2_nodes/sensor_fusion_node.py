"""
sensor_fusion_node.py - Main ROS2 node orchestrating the system
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Imu, NavSatFix
from geometry_msgs.msg import PoseStamped
import threading
import time
import numpy as np

class AdaptiveSensorFusionNode(Node):
    """Main ROS2 node for adaptive sensor fusion"""
    
    def __init__(self):
        super().__init__('adaptive_sensor_fusion')
        
        # Declare parameters
        self.declare_parameter('time_tolerance_ms', 50.0)
        self.declare_parameter('fusion_rate_hz', 50.0)
        self.declare_parameter('sensor_detection_interval', 1.0)
        self.declare_parameter('enable_validation', True)
        self.declare_parameter('log_dir', 'logs')
        self.declare_parameter('min_sensors_for_fusion', 2)
        
        # Get parameter values
        time_tolerance_ms = self.get_parameter('time_tolerance_ms').get_parameter_value().double_value
        fusion_rate_hz = self.get_parameter('fusion_rate_hz').get_parameter_value().double_value
        self.sensor_detection_interval = self.get_parameter('sensor_detection_interval').get_parameter_value().double_value
        enable_validation = self.get_parameter('enable_validation').get_parameter_value().bool_value
        log_dir = self.get_parameter('log_dir').get_parameter_value().string_value
        self.min_sensors_for_fusion = self.get_parameter('min_sensors_for_fusion').get_parameter_value().integer_value
        
        # Initialize components
        from adaptive_sensor_fusion.sensor_manager.sensor_registry import SensorRegistry
        from adaptive_sensor_fusion.sensor_manager.sensor_loader import SensorLoader
        from adaptive_sensor_fusion.fusion.algorithm_selector import AlgorithmSelector
        from adaptive_sensor_fusion.preprocessing.synchronizer import MultiSensorSynchronizer
        from adaptive_sensor_fusion.logging.data_logger import DataLogger
        
        if enable_validation:
            from adaptive_sensor_fusion.preprocessing.data_validator import DataValidator
            self.data_validator = DataValidator()
        else:
            self.data_validator = None
        
        self.sensor_registry = SensorRegistry()
        self.sensor_loader = SensorLoader()
        self.algorithm_selector = AlgorithmSelector()
        self.synchronizer = MultiSensorSynchronizer(time_tolerance_ms=time_tolerance_ms)
        self.data_logger = DataLogger(log_dir=log_dir)
        
        # Configure QoS profiles
        # Sensor data: Best effort with latest messages
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Fused output: Reliable delivery
        fused_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # ROS2 subscribers
        try:
            self.imu_sub = self.create_subscription(
                Imu, '/imu/data', self.imu_callback, sensor_qos
            )
            self.get_logger().info('✓ Subscribed to /imu/data')
        except Exception as e:
            self.get_logger().error(f'Failed to create IMU subscriber: {e}')
            self.imu_sub = None
        
        try:
            self.gps_sub = self.create_subscription(
                NavSatFix, '/gps/fix', self.gps_callback, sensor_qos
            )
            self.get_logger().info('✓ Subscribed to /gps/fix')
        except Exception as e:
            self.get_logger().error(f'Failed to create GPS subscriber: {e}')
            self.gps_sub = None
        
        # ROS2 publishers
        try:
            self.fused_pose_pub = self.create_publisher(
                PoseStamped, '/fused_pose', fused_qos
            )
            self.get_logger().info('✓ Publisher created for /fused_pose')
        except Exception as e:
            self.get_logger().error(f'Failed to create fused pose publisher: {e}')
            self.fused_pose_pub = None
        
        # Fusion timer
        fusion_period = 1.0 / fusion_rate_hz
        self.fusion_timer = self.create_timer(fusion_period, self.fusion_callback)
        
        # Sensor detection thread
        self.detection_thread = None
        self._running = True
        self._start_sensor_detection()
        
        self.get_logger().info('🚀 Adaptive Sensor Fusion Node Started')
        self.get_logger().info(f'  Fusion rate: {fusion_rate_hz} Hz')
        self.get_logger().info(f'  Time tolerance: {time_tolerance_ms} ms')
        self.get_logger().info(f'  Validation: {"enabled" if enable_validation else "disabled"}')
    
    def _start_sensor_detection(self):
        """Start sensor detection thread"""
        if self.detection_thread is None or not self.detection_thread.is_alive():
            self.detection_thread = threading.Thread(target=self.sensor_detection_loop)
            self.detection_thread.daemon = True
            self.detection_thread.start()
    
    def sensor_detection_loop(self):
        """Continuously detect and register new sensors"""
        while rclpy.ok() and self._running:
            try:
                detected_sensors = self.sensor_loader.detect_connected_sensors()
                
                for sensor_info in detected_sensors:
                    sensor_id = f"{sensor_info['type']}_{sensor_info.get('port', 'default')}"
                    
                    if sensor_id not in self.sensor_registry.get_all_sensors():
                        # Create and register new sensor
                        try:
                            sensor_obj = self.sensor_loader.instantiate_sensor(
                                sensor_info['type'],
                                sensor_id,
                                sensor_info
                            )
                            if sensor_obj.connect():
                                self.sensor_registry.register_sensor(sensor_id, sensor_obj)
                                self.synchronizer.add_sensor_stream(sensor_id)
                                
                                self.get_logger().info(f'✓ Detected and registered: {sensor_id}')
                                self.data_logger.log_event('sensor_connected', {'sensor_id': sensor_id})
                            else:
                                self.get_logger().warn(f'Failed to connect to sensor: {sensor_id}')
                        except Exception as e:
                            self.get_logger().error(f'Failed to register {sensor_id}: {e}', exc_info=True)
            except Exception as e:
                self.get_logger().error(f'Error in sensor detection loop: {e}', exc_info=True)
            
            time.sleep(self.sensor_detection_interval)
    
    def imu_callback(self, msg: Imu):
        """Handle IMU data"""
        try:
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            
            sensor_data = {
                'timestamp': timestamp,
                'acceleration': [
                    msg.linear_acceleration.x, 
                    msg.linear_acceleration.y,
                    msg.linear_acceleration.z
                ],
                'gyroscope': [
                    msg.angular_velocity.x,
                    msg.angular_velocity.y,
                    msg.angular_velocity.z
                ],
                'magnetometer': [
                    msg.orientation.x if hasattr(msg, 'orientation') else 0.0,
                    msg.orientation.y if hasattr(msg, 'orientation') else 0.0,
                    msg.orientation.z if hasattr(msg, 'orientation') else 0.0
                ]
            }
            
            # Validate data if enabled
            if self.data_validator:
                validation_result = self.data_validator.validate('IMU', sensor_data, timestamp)
                if not validation_result.is_valid:
                    self.get_logger().warn(f'IMU validation failed: {validation_result.issues}')
                    if validation_result.quality_score < 0.5:
                        return  # Skip low quality data
            
            self.synchronizer.push_data('IMU', sensor_data)
            
            # Log data
            try:
                accel_array = np.array(sensor_data['acceleration'], dtype='f8')
                self.data_logger.log_sensor_data('IMU', timestamp, accel_array)
            except Exception as e:
                self.get_logger().debug(f'Failed to log IMU data: {e}')
                
        except Exception as e:
            self.get_logger().error(f'Error in IMU callback: {e}', exc_info=True)
    
    def gps_callback(self, msg: NavSatFix):
        """Handle GPS data"""
        try:
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            
            sensor_data = {
                'timestamp': timestamp,
                'position': [msg.latitude, msg.longitude, msg.altitude],
                'velocity': [
                    msg.velocity.x if hasattr(msg, 'velocity') else 0.0,
                    msg.velocity.y if hasattr(msg, 'velocity') else 0.0,
                    msg.velocity.z if hasattr(msg, 'velocity') else 0.0
                ],
                'hdop': msg.position_covariance[0] if len(msg.position_covariance) > 0 else 1.0,
                'satellites': 12  # Default if not available
            }
            
            # Validate data if enabled
            if self.data_validator:
                validation_result = self.data_validator.validate('GPS', sensor_data, timestamp)
                if not validation_result.is_valid:
                    self.get_logger().warn(f'GPS validation failed: {validation_result.issues}')
                    if validation_result.quality_score < 0.5:
                        return  # Skip low quality data
            
            self.synchronizer.push_data('GPS', sensor_data)
            
            # Log data
            try:
                pos_array = np.array(sensor_data['position'], dtype='f8')
                self.data_logger.log_sensor_data('GPS', timestamp, pos_array)
            except Exception as e:
                self.get_logger().debug(f'Failed to log GPS data: {e}')
                
        except Exception as e:
            self.get_logger().error(f'Error in GPS callback: {e}', exc_info=True)
    
    def fusion_callback(self):
        """Main fusion loop"""
        try:
            # Get active sensors
            active_sensors = self.sensor_registry.get_active_sensors()
            
            if len(active_sensors) < self.min_sensors_for_fusion:
                return  # Need at least minimum number of sensors for fusion
            
            # Get sensor types
            sensor_types = []
            for sid in active_sensors:
                try:
                    capabilities = self.sensor_registry.get_sensor_capabilities(sid)
                    if capabilities:
                        sensor_types.append(capabilities.sensor_type)
                except Exception as e:
                    self.get_logger().debug(f'Failed to get capabilities for {sid}: {e}')
            
            if len(sensor_types) < self.min_sensors_for_fusion:
                return
            
            # Select appropriate algorithm
            algorithm_name = self.algorithm_selector.select_algorithm(sensor_types)
            
            if not algorithm_name:
                return
            
            # Get synchronized data
            current_time = time.time()
            sync_data = self.synchronizer.get_synchronized_data(current_time)
            
            if len(sync_data) < self.min_sensors_for_fusion:
                return
            
            # Perform fusion
            from adaptive_sensor_fusion.fusion.fusion_algorithms import IMUGPSFusion
            
            if 'IMU' in sync_data and 'GPS' in sync_data:
                try:
                    fusion_algo = IMUGPSFusion()
                    result = fusion_algo.fuse(
                        sync_data.get('IMU'),
                        sync_data.get('GPS'),
                        current_time
                    )
                    
                    if result is None:
                        return
                    
                    # Validate result
                    if not isinstance(result.state, np.ndarray):
                        self.get_logger().warn('Invalid fusion result: state is not numpy array')
                        return
                    
                    if len(result.state) < 3:
                        self.get_logger().warn('Invalid fusion result: state dimension too small')
                        return
                    
                    # Log fusion output
                    self.data_logger.log_fusion_output(result)
                    
                    # Publish fused pose
                    if self.fused_pose_pub:
                        pose_msg = PoseStamped()
                        pose_msg.header.stamp = self.get_clock().now().to_msg()
                        pose_msg.header.frame_id = 'map'
                        pose_msg.pose.position.x = float(result.state[0])
                        pose_msg.pose.position.y = float(result.state[1])
                        pose_msg.pose.position.z = float(result.state[2])
                        
                        # Add orientation if available
                        if len(result.state) >= 6:
                            # Convert velocity to quaternion (simplified)
                            pass
                        
                        self.fused_pose_pub.publish(pose_msg)
                        
                except Exception as e:
                    self.get_logger().error(f'Error in fusion: {e}', exc_info=True)
                    
        except Exception as e:
            self.get_logger().error(f'Error in fusion callback: {e}', exc_info=True)
    
    def shutdown(self):
        """Clean shutdown"""
        self._running = False
        
        # Wait for detection thread
        if self.detection_thread and self.detection_thread.is_alive():
            self.detection_thread.join(timeout=2.0)
        
        # Close logger
        try:
            self.data_logger.close()
        except Exception as e:
            self.get_logger().error(f'Error closing data logger: {e}')
        
        self.get_logger().info('✓ Sensor Fusion Node Shutdown Complete')

def main(args=None):
    rclpy.init(args=args)
    node = AdaptiveSensorFusionNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutdown requested')
    except Exception as e:
        node.get_logger().error(f'Error in main loop: {e}', exc_info=True)
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
