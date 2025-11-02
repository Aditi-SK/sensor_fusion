"""
sensor_fusion_node.py - Main ROS2 node orchestrating the system
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, NavSatFix
from geometry_msgs.msg import PoseStamped
import threading
import time

class AdaptiveSensorFusionNode(Node):
    """Main ROS2 node for adaptive sensor fusion"""
    
    def __init__(self):
        super().__init__('adaptive_sensor_fusion')
        
        # Initialize components
        from sensor_registry import SensorRegistry
        from sensor_loader import SensorLoader
        from algorithm_selector import AlgorithmSelector
        from synchronizer import MultiSensorSynchronizer
        from data_logger import DataLogger
        
        self.sensor_registry = SensorRegistry()
        self.sensor_loader = SensorLoader()
        self.algorithm_selector = AlgorithmSelector()
        self.synchronizer = MultiSensorSynchronizer(time_tolerance_ms=50.0)
        self.data_logger = DataLogger()
        
        # ROS2 subscribers
        self.imu_sub = self.create_subscription(
            Imu, '/imu/data', self.imu_callback, 10
        )
        self.gps_sub = self.create_subscription(
            NavSatFix, '/gps/fix', self.gps_callback, 10
        )
        
        # ROS2 publishers
        self.fused_pose_pub = self.create_publisher(
            PoseStamped, '/fused_pose', 10
        )
        
        # Fusion timer
        self.fusion_timer = self.create_timer(0.02, self.fusion_callback)  # 50 Hz
        
        # Sensor detection thread
        self.detection_thread = threading.Thread(target=self.sensor_detection_loop)
        self.detection_thread.daemon = True
        self.detection_thread.start()
        
        self.get_logger().info('🚀 Adaptive Sensor Fusion Node Started')
    
    def sensor_detection_loop(self):
        """Continuously detect and register new sensors"""
        while rclpy.ok():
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
                        sensor_obj.connect()
                        self.sensor_registry.register_sensor(sensor_id, sensor_obj)
                        self.synchronizer.add_sensor_stream(sensor_id)
                        
                        self.get_logger().info(f'✓ Detected and registered: {sensor_id}')
                        self.data_logger.log_event('sensor_connected', {'sensor_id': sensor_id})
                    except Exception as e:
                        self.get_logger().error(f'Failed to register {sensor_id}: {e}')
            
            time.sleep(1.0)  # Check every second
    
    def imu_callback(self, msg: Imu):
        """Handle IMU data"""
        sensor_data = {
            'timestamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            'acceleration': [msg.linear_acceleration.x, 
                           msg.linear_acceleration.y,
                           msg.linear_acceleration.z],
            'gyroscope': [msg.angular_velocity.x,
                         msg.angular_velocity.y,
                         msg.angular_velocity.z]
        }
        self.synchronizer.push_data('IMU', sensor_data)
        self.data_logger.log_sensor_data('IMU', sensor_data['timestamp'], 
                                        sensor_data['acceleration'])
    
    def gps_callback(self, msg: NavSatFix):
        """Handle GPS data"""
        sensor_data = {
            'timestamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            'position': [msg.latitude, msg.longitude, msg.altitude]
        }
        self.synchronizer.push_data('GPS', sensor_data)
        self.data_logger.log_sensor_data('GPS', sensor_data['timestamp'],
                                        sensor_data['position'])
    
    def fusion_callback(self):
        """Main fusion loop"""
        # Get active sensors
        active_sensors = self.sensor_registry.get_active_sensors()
        sensor_types = [self.sensor_registry.get_sensor_capabilities(sid).sensor_type 
                       for sid in active_sensors]
        
        if len(sensor_types) < 2:
            return  # Need at least 2 sensors for fusion
        
        # Select appropriate algorithm
        algorithm_name = self.algorithm_selector.select_algorithm(sensor_types)
        
        if not algorithm_name:
            return
        
        # Get synchronized data
        current_time = time.time()
        sync_data = self.synchronizer.get_synchronized_data(current_time)
        
        if len(sync_data) < 2:
            return
        
        # Perform fusion (simplified)
        from fusion_algorithms import IMUGPSFusion
        
        if 'IMU' in sync_data and 'GPS' in sync_data:
            fusion_algo = IMUGPSFusion()
            result = fusion_algo.fuse(
                sync_data.get('IMU'),
                sync_data.get('GPS'),
                current_time
            )
            
            # Log fusion output
            self.data_logger.log_fusion_output(result)
            
            # Publish fused pose
            pose_msg = PoseStamped()
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.header.frame_id = 'map'
            pose_msg.pose.position.x = result.state[0]
            pose_msg.pose.position.y = result.state[1]
            pose_msg.pose.position.z = result.state[2]
            
            self.fused_pose_pub.publish(pose_msg)
    
    def shutdown(self):
        """Clean shutdown"""
        self.data_logger.close()
        self.get_logger().info('✓ Sensor Fusion Node Shutdown Complete')

def main(args=None):
    rclpy.init(args=args)
    node = AdaptiveSensorFusionNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
