"""
visualization_node.py - ROS2 visualization node for sensor fusion output
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Header
import numpy as np

class SensorFusionVisualizationNode(Node):
    """ROS2 node for visualizing sensor fusion output"""
    
    def __init__(self):
        super().__init__('sensor_fusion_visualization')
        
        # Declare parameters
        self.declare_parameter('fused_pose_topic', '/fused_pose')
        self.declare_parameter('marker_topic', '/fusion_markers')
        self.declare_parameter('marker_lifetime', 1.0)
        self.declare_parameter('show_trajectory', True)
        self.declare_parameter('trajectory_length', 100)
        
        # Get parameter values
        fused_pose_topic = self.get_parameter('fused_pose_topic').get_parameter_value().string_value
        marker_topic = self.get_parameter('marker_topic').get_parameter_value().string_value
        self.marker_lifetime = self.get_parameter('marker_lifetime').get_parameter_value().double_value
        self.show_trajectory = self.get_parameter('show_trajectory').get_parameter_value().bool_value
        self.trajectory_length = self.get_parameter('trajectory_length').get_parameter_value().integer_value
        
        # Trajectory storage
        self.trajectory = []
        self.trajectory_lock = __import__('threading').Lock()
        
        # Configure QoS
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Subscriber for fused pose
        try:
            self.pose_sub = self.create_subscription(
                PoseStamped,
                fused_pose_topic,
                self.pose_callback,
                qos_profile
            )
            self.get_logger().info(f'✓ Subscribed to {fused_pose_topic}')
        except Exception as e:
            self.get_logger().error(f'Failed to create pose subscriber: {e}')
            self.pose_sub = None
        
        # Publisher for markers
        try:
            self.marker_pub = self.create_publisher(
                MarkerArray,
                marker_topic,
                qos_profile
            )
            self.get_logger().info(f'✓ Publishing markers to {marker_topic}')
        except Exception as e:
            self.get_logger().error(f'Failed to create marker publisher: {e}')
            self.marker_pub = None
        
        # Timer for publishing markers
        self.marker_timer = self.create_timer(0.1, self.publish_markers)  # 10 Hz
        
        self.get_logger().info('🚀 Sensor Fusion Visualization Node Started')
    
    def pose_callback(self, msg: PoseStamped):
        """Handle fused pose messages"""
        try:
            # Extract position
            position = [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z
            ]
            
            # Extract orientation
            orientation = [
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w
            ]
            
            # Store in trajectory
            if self.show_trajectory:
                with self.trajectory_lock:
                    self.trajectory.append({
                        'timestamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                        'position': position,
                        'orientation': orientation
                    })
                    
                    # Limit trajectory length
                    if len(self.trajectory) > self.trajectory_length:
                        self.trajectory.pop(0)
                        
        except Exception as e:
            self.get_logger().error(f'Error in pose callback: {e}', exc_info=True)
    
    def publish_markers(self):
        """Publish visualization markers"""
        if self.marker_pub is None:
            return
        
        try:
            marker_array = MarkerArray()
            
            # Current pose marker
            with self.trajectory_lock:
                if len(self.trajectory) > 0:
                    latest = self.trajectory[-1]
                    
                    # Create pose marker (arrow)
                    pose_marker = Marker()
                    pose_marker.header = Header()
                    pose_marker.header.frame_id = 'map'
                    pose_marker.header.stamp = self.get_clock().now().to_msg()
                    pose_marker.ns = 'fusion_pose'
                    pose_marker.id = 0
                    pose_marker.type = Marker.ARROW
                    pose_marker.action = Marker.ADD
                    
                    # Position
                    pose_marker.pose.position.x = latest['position'][0]
                    pose_marker.pose.position.y = latest['position'][1]
                    pose_marker.pose.position.z = latest['position'][2]
                    
                    # Orientation
                    pose_marker.pose.orientation.x = latest['orientation'][0]
                    pose_marker.pose.orientation.y = latest['orientation'][1]
                    pose_marker.pose.orientation.z = latest['orientation'][2]
                    pose_marker.pose.orientation.w = latest['orientation'][3]
                    
                    # Scale
                    pose_marker.scale.x = 1.0  # Arrow length
                    pose_marker.scale.y = 0.1  # Arrow width
                    pose_marker.scale.z = 0.1  # Arrow height
                    
                    # Color (green for fused pose)
                    pose_marker.color = ColorRGBA()
                    pose_marker.color.r = 0.0
                    pose_marker.color.g = 1.0
                    pose_marker.color.b = 0.0
                    pose_marker.color.a = 1.0
                    
                    pose_marker.lifetime.sec = int(self.marker_lifetime)
                    pose_marker.lifetime.nanosec = int((self.marker_lifetime % 1) * 1e9)
                    
                    marker_array.markers.append(pose_marker)
                    
                    # Trajectory marker (line strip)
                    if self.show_trajectory and len(self.trajectory) > 1:
                        trajectory_marker = Marker()
                        trajectory_marker.header = Header()
                        trajectory_marker.header.frame_id = 'map'
                        trajectory_marker.header.stamp = self.get_clock().now().to_msg()
                        trajectory_marker.ns = 'fusion_trajectory'
                        trajectory_marker.id = 1
                        trajectory_marker.type = Marker.LINE_STRIP
                        trajectory_marker.action = Marker.ADD
                        
                        # Add points to line strip
                        for point in self.trajectory:
                            from geometry_msgs.msg import Point
                            p = Point()
                            p.x = point['position'][0]
                            p.y = point['position'][1]
                            p.z = point['position'][2]
                            trajectory_marker.points.append(p)
                            
                            # Color gradient (red to green)
                            c = ColorRGBA()
                            t = len(self.trajectory)
                            idx = self.trajectory.index(point)
                            c.r = 1.0 - (idx / t) if t > 0 else 1.0
                            c.g = idx / t if t > 0 else 0.0
                            c.b = 0.0
                            c.a = 0.8
                            trajectory_marker.colors.append(c)
                        
                        # Scale
                        trajectory_marker.scale.x = 0.05  # Line width
                        
                        trajectory_marker.lifetime.sec = int(self.marker_lifetime)
                        trajectory_marker.lifetime.nanosec = int((self.marker_lifetime % 1) * 1e9)
                        
                        marker_array.markers.append(trajectory_marker)
                    
                    # Uncertainty ellipsoid (if covariance available)
                    # Placeholder for future implementation
            
            # Publish markers
            if len(marker_array.markers) > 0:
                self.marker_pub.publish(marker_array)
                
        except Exception as e:
            self.get_logger().error(f'Error publishing markers: {e}', exc_info=True)

def main(args=None):
    rclpy.init(args=args)
    node = SensorFusionVisualizationNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutdown requested')
    except Exception as e:
        node.get_logger().error(f'Error in main loop: {e}', exc_info=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
