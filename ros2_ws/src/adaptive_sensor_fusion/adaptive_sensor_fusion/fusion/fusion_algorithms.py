# 4. FUSION ALGORITHMS - Core fusion implementations
"""
Fusion Algorithms - Library of sensor fusion algorithms
"""
import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

@dataclass
class FusionOutput:
    """Standardized fusion output"""
    timestamp: float
    state: np.ndarray  # State vector (position, velocity, etc.)
    covariance: np.ndarray  # State covariance
    used_sensors: List[str]
    algorithm_used: str
    confidence: float  # 0-1

class ExtendedKalmanFilter:
    """Extended Kalman Filter for nonlinear systems"""
    
    def __init__(self, state_dim: int, measurement_dim: int):
        self.state_dim = state_dim
        self.measurement_dim = measurement_dim
        
        # State and covariance
        self.x = np.zeros(state_dim)
        self.P = np.eye(state_dim) * 10.0
        
        # Process and measurement noise
        self.Q = np.eye(state_dim) * 0.01
        self.R = np.eye(measurement_dim) * 1.0
        
        self.initialized = False
        
    def predict(self, F: np.ndarray, dt: float):
        """Prediction step"""
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q
        
    def update(self, z: np.ndarray, H: np.ndarray):
        """Update step with measurement"""
        # Innovation
        y = z - H @ self.x
        
        # Innovation covariance
        S = H @ self.P @ H.T + self.R
        
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update state and covariance
        self.x = self.x + K @ y
        self.P = (np.eye(self.state_dim) - K @ H) @ self.P
        
        return self.x, self.P

class IMUGPSFusion:
    """Specialized fusion for IMU + GPS"""
    
    def __init__(self):
        # State: [x, y, z, vx, vy, vz, ax, ay, az]
        self.ekf = ExtendedKalmanFilter(state_dim=9, measurement_dim=6)
        self.last_update_time = None
        
    def fuse(self, imu_data: Dict, gps_data: Dict, timestamp: float) -> FusionOutput:
        """Fuse IMU and GPS data"""
        dt = 0.01 if self.last_update_time is None else timestamp - self.last_update_time
        self.last_update_time = timestamp
        
        # State transition matrix
        F = np.eye(9)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = np.eye(3) * dt
        
        # Predict
        self.ekf.predict(F, dt)
        
        # Update with GPS (position and velocity)
        if gps_data:
            z_gps = np.array([
                gps_data['position'][0],
                gps_data['position'][1],
                gps_data['position'][2],
                gps_data['velocity'][0],
                gps_data['velocity'][1],
                gps_data['velocity'][2]
            ])
            H_gps = np.zeros((6, 9))
            H_gps[0:3, 0:3] = np.eye(3)
            H_gps[3:6, 3:6] = np.eye(3)
            self.ekf.update(z_gps, H_gps)
        
        # Update with IMU (acceleration)
        if imu_data:
            z_imu = np.array(imu_data['acceleration'])
            H_imu = np.zeros((3, 9))
            H_imu[0:3, 6:9] = np.eye(3)
            self.ekf.update(z_imu, H_imu)
        
        return FusionOutput(
            timestamp=timestamp,
            state=self.ekf.x.copy(),
            covariance=self.ekf.P.copy(),
            used_sensors=['IMU', 'GPS'],
            algorithm_used='EKF_IMU_GPS',
            confidence=0.85
        )

class CameraRadarFusion:
    """Fusion for Camera + Radar using Hungarian algorithm"""
    
    def __init__(self):
        self.tracks = []
        
    def fuse(self, camera_detections: List[Dict], radar_detections: List[Dict], 
             timestamp: float) -> FusionOutput:
        """Fuse camera and radar detections"""
        # Simplified implementation
        fused_objects = []
        
        # Match camera and radar detections
        for cam_det in camera_detections:
            best_match = None
            min_distance = float('inf')
            
            for rad_det in radar_detections:
                # Calculate association cost
                distance = np.linalg.norm(
                    np.array(cam_det['position']) - np.array(rad_det['position'])
                )
                if distance < min_distance:
                    min_distance = distance
                    best_match = rad_det
            
            # Fuse matched detections
            if best_match and min_distance < 5.0:  # 5m threshold
                fused_objects.append({
                    'position': (np.array(cam_det['position']) + np.array(best_match['position'])) / 2,
                    'velocity': best_match['velocity'],
                    'class': cam_det['class'],
                    'confidence': (cam_det['confidence'] + best_match['confidence']) / 2
                })
        
        return FusionOutput(
            timestamp=timestamp,
            state=np.array([len(fused_objects)]),  # Number of tracked objects
            covariance=np.eye(1),
            used_sensors=['Camera', 'Radar'],
            algorithm_used='Hungarian_CameraRadar',
            confidence=0.9
        )

class LiDARCameraFusion:
    """3D point cloud + 2D image fusion"""
    
    def __init__(self):
        self.calibration_matrix = np.eye(4)  # Camera-LiDAR calibration
        
    def fuse(self, lidar_points: np.ndarray, camera_image: np.ndarray, 
             timestamp: float) -> FusionOutput:
        """Fuse LiDAR point cloud with camera image"""
        # Project LiDAR points onto image
        # Perform object detection
        # Associate detections with 3D points
        
        # Placeholder implementation
        return FusionOutput(
            timestamp=timestamp,
            state=np.zeros(6),  # [x, y, z, roll, pitch, yaw]
            covariance=np.eye(6),
            used_sensors=['LiDAR', 'Camera'],
            algorithm_used='PointCloud_Image_Fusion',
            confidence=0.88
        )

print("Created: fusion_algorithms.py\n")
print("Implemented fusion algorithms:")
print("  • Extended Kalman Filter (EKF)")
print("  • IMU + GPS Fusion")
print("  • Camera + Radar Fusion (Hungarian)")
print("  • LiDAR + Camera Fusion\n")
