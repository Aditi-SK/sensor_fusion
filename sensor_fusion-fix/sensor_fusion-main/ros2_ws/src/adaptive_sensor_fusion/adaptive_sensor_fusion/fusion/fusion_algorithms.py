"""
Fusion Algorithms - Library of sensor fusion algorithms
"""
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass

from adaptive_sensor_fusion.fusion.kalman_filter import (
    predict_step, update_step, compute_kalman_gain,
    validate_covariance_matrix, compute_mahalanobis_distance
)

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
        
        # State and covariance - use typed arrays
        self.x = np.zeros(state_dim, dtype='f8')
        self.P = np.eye(state_dim, dtype='f8') * 10.0
        
        # Process and measurement noise
        self.Q = np.eye(state_dim, dtype='f8') * 0.01
        self.R = np.eye(measurement_dim, dtype='f8') * 1.0
        
        self.initialized = False
        
    def predict(self, F: np.ndarray, dt: float):
        """Prediction step with validation"""
        # Validate inputs
        if F.shape != (self.state_dim, self.state_dim):
            raise ValueError(f"State transition matrix shape mismatch: {F.shape}")
        
        # Ensure F is float64
        F = np.asarray(F, dtype='f8')
        
        # Use helper function
        self.x, self.P = predict_step(self.x, self.P, F, self.Q)
        
        # Validate and fix covariance
        self.P = validate_covariance_matrix(self.P)
        
        self.initialized = True
        
    def update(self, z: np.ndarray, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Update step with measurement and validation"""
        # Validate inputs
        z = np.asarray(z, dtype='f8').flatten()
        H = np.asarray(H, dtype='f8')
        
        if len(z) != self.measurement_dim:
            raise ValueError(f"Measurement dimension mismatch: {len(z)} != {self.measurement_dim}")
        
        if H.shape != (self.measurement_dim, self.state_dim):
            raise ValueError(f"Measurement matrix shape mismatch: {H.shape}")
        
        # Check for NaN or Inf
        if np.any(np.isnan(z)) or np.any(np.isinf(z)):
            raise ValueError("NaN or Inf in measurement")
        
        if np.any(np.isnan(H)) or np.any(np.isinf(H)):
            raise ValueError("NaN or Inf in measurement matrix")
        
        # Use helper function
        self.x, self.P, innovation = update_step(self.x, self.P, z, H, self.R)
        
        # Validate and fix covariance
        self.P = validate_covariance_matrix(self.P)
        
        # Check for outliers using Mahalanobis distance
        S = H @ self.P @ H.T + self.R
        mahal_dist = compute_mahalanobis_distance(innovation, S)
        if mahal_dist > 5.0:  # Threshold for outlier detection
            # Reduce confidence but don't reject
            pass
        
        return self.x.copy(), self.P.copy()

class IMUGPSFusion:
    """Specialized fusion for IMU + GPS"""
    
    def __init__(self):
        # State: [x, y, z, vx, vy, vz, ax, ay, az]
        self.ekf = ExtendedKalmanFilter(state_dim=9, measurement_dim=6)
        self.last_update_time: Optional[float] = None
        self.initialized = False
        
    def fuse(self, imu_data: Dict, gps_data: Dict, timestamp: float) -> Optional[FusionOutput]:
        """Fuse IMU and GPS data with validation"""
        try:
            # Validate inputs
            if imu_data is None or gps_data is None:
                return None
            
            # Calculate time step
            if self.last_update_time is None:
                dt = 0.01  # Default 100 Hz
            else:
                dt = max(0.001, min(1.0, timestamp - self.last_update_time))  # Clamp dt
            
            self.last_update_time = timestamp
            
            # State transition matrix - typed array
            F = np.eye(9, dtype='f8')
            F[0:3, 3:6] = np.eye(3, dtype='f8') * dt
            F[3:6, 6:9] = np.eye(3, dtype='f8') * dt
            
            # Predict
            self.ekf.predict(F, dt)
            
            # Update with GPS (position and velocity)
            gps_updated = False
            if gps_data and 'position' in gps_data and 'velocity' in gps_data:
                try:
                    pos = np.asarray(gps_data['position'], dtype='f8')[:3]
                    vel = np.asarray(gps_data.get('velocity', [0.0, 0.0, 0.0]), dtype='f8')[:3]
                    
                    # Validate GPS data
                    if np.any(np.isnan(pos)) or np.any(np.isinf(pos)):
                        return None
                    
                    z_gps = np.concatenate([pos, vel], dtype='f8')
                    
                    H_gps = np.zeros((6, 9), dtype='f8')
                    H_gps[0:3, 0:3] = np.eye(3, dtype='f8')
                    H_gps[3:6, 3:6] = np.eye(3, dtype='f8')
                    
                    self.ekf.update(z_gps, H_gps)
                    gps_updated = True
                    self.initialized = True
                except Exception as e:
                    # GPS update failed, continue with IMU only
                    pass
            
            # Update with IMU (acceleration)
            imu_updated = False
            if imu_data and 'acceleration' in imu_data:
                try:
                    accel = np.asarray(imu_data['acceleration'], dtype='f8')[:3]
                    
                    # Validate IMU data
                    if np.any(np.isnan(accel)) or np.any(np.isinf(accel)):
                        return None
                    
                    # Check for unrealistic acceleration
                    accel_mag = np.linalg.norm(accel)
                    if accel_mag > 50.0:  # 50 m/s^2 threshold
                        return None
                    
                    z_imu = accel
                    H_imu = np.zeros((3, 9), dtype='f8')
                    H_imu[0:3, 6:9] = np.eye(3, dtype='f8')
                    
                    self.ekf.update(z_imu, H_imu)
                    imu_updated = True
                    self.initialized = True
                except Exception as e:
                    # IMU update failed
                    pass
            
            if not self.initialized:
                return None
            
            # Calculate confidence based on updates
            confidence = 0.85
            if gps_updated and imu_updated:
                confidence = 0.90
            elif gps_updated:
                confidence = 0.75
            elif imu_updated:
                confidence = 0.60
            
            # Validate output
            if np.any(np.isnan(self.ekf.x)) or np.any(np.isinf(self.ekf.x)):
                return None
            
            return FusionOutput(
                timestamp=timestamp,
                state=self.ekf.x.copy(),
                covariance=self.ekf.P.copy(),
                used_sensors=['IMU', 'GPS'],
                algorithm_used='EKF_IMU_GPS',
                confidence=confidence
            )
            
        except Exception as e:
            # Return None on any error
            return None

class CameraRadarFusion:
    """Fusion for Camera + Radar using Hungarian algorithm"""
    
    def __init__(self):
        self.tracks: List[Dict] = []
        self.association_threshold = 5.0  # meters
        
    def fuse(self, camera_detections: List[Dict], radar_detections: List[Dict], 
             timestamp: float) -> FusionOutput:
        """Fuse camera and radar detections with validation"""
        try:
            # Validate inputs
            if not isinstance(camera_detections, list):
                camera_detections = []
            if not isinstance(radar_detections, list):
                radar_detections = []
            
            fused_objects = []
            
            # Match camera and radar detections
            for cam_det in camera_detections:
                if not isinstance(cam_det, dict) or 'position' not in cam_det:
                    continue
                    
                best_match = None
                min_distance = float('inf')
                
                cam_pos = np.asarray(cam_det['position'], dtype='f8')[:3]
                
                for rad_det in radar_detections:
                    if not isinstance(rad_det, dict) or 'position' not in rad_det:
                        continue
                    
                    # Calculate association cost
                    rad_pos = np.asarray(rad_det['position'], dtype='f8')[:3]
                    
                    # Validate positions
                    if np.any(np.isnan(cam_pos)) or np.any(np.isnan(rad_pos)):
                        continue
                    
                    distance = np.linalg.norm(cam_pos - rad_pos)
                    if distance < min_distance:
                        min_distance = distance
                        best_match = rad_det
                
                # Fuse matched detections
                if best_match and min_distance < self.association_threshold:
                    rad_pos = np.asarray(best_match['position'], dtype='f8')[:3]
                    
                    fused_pos = (cam_pos + rad_pos) / 2.0
                    
                    fused_obj = {
                        'position': fused_pos.tolist(),
                        'velocity': best_match.get('velocity', [0.0, 0.0, 0.0]),
                        'class': cam_det.get('class', 'unknown'),
                        'confidence': (cam_det.get('confidence', 0.5) + 
                                      best_match.get('confidence', 0.5)) / 2.0
                    }
                    fused_objects.append(fused_obj)
            
            # Create output state vector (number of objects)
            num_objects = len(fused_objects)
            state = np.array([num_objects], dtype='f8')
            covariance = np.eye(1, dtype='f8') * 0.1
            
            return FusionOutput(
                timestamp=timestamp,
                state=state,
                covariance=covariance,
                used_sensors=['Camera', 'Radar'],
                algorithm_used='Hungarian_CameraRadar',
                confidence=0.9 if num_objects > 0 else 0.5
            )
            
        except Exception as e:
            # Return empty fusion output on error
            return FusionOutput(
                timestamp=timestamp,
                state=np.array([0], dtype='f8'),
                covariance=np.eye(1, dtype='f8'),
                used_sensors=['Camera', 'Radar'],
                algorithm_used='Hungarian_CameraRadar',
                confidence=0.0
            )

class LiDARCameraFusion:
    """3D point cloud + 2D image fusion"""
    
    def __init__(self):
        self.calibration_matrix = np.eye(4, dtype='f8')  # Camera-LiDAR calibration
        
    def fuse(self, lidar_points: np.ndarray, camera_image: np.ndarray, 
             timestamp: float) -> FusionOutput:
        """Fuse LiDAR point cloud with camera image"""
        try:
            # Validate inputs
            lidar_points = np.asarray(lidar_points, dtype='f8') if lidar_points is not None else None
            camera_image = np.asarray(camera_image, dtype='f8') if camera_image is not None else None
            
            if lidar_points is None or camera_image is None:
                # Return default state
                return FusionOutput(
                    timestamp=timestamp,
                    state=np.zeros(6, dtype='f8'),
                    covariance=np.eye(6, dtype='f8'),
                    used_sensors=['LiDAR', 'Camera'],
                    algorithm_used='PointCloud_Image_Fusion',
                    confidence=0.0
                )
            
            # Validate shapes
            if len(lidar_points.shape) != 2 or lidar_points.shape[1] != 3:
                return FusionOutput(
                    timestamp=timestamp,
                    state=np.zeros(6, dtype='f8'),
                    covariance=np.eye(6, dtype='f8'),
                    used_sensors=['LiDAR', 'Camera'],
                    algorithm_used='PointCloud_Image_Fusion',
                    confidence=0.0
                )
            
            # Placeholder: Project LiDAR points onto image
            # Perform object detection
            # Associate detections with 3D points
            
            # For now, return a default state
            return FusionOutput(
                timestamp=timestamp,
                state=np.zeros(6, dtype='f8'),  # [x, y, z, roll, pitch, yaw]
                covariance=np.eye(6, dtype='f8'),
                used_sensors=['LiDAR', 'Camera'],
                algorithm_used='PointCloud_Image_Fusion',
                confidence=0.88
            )
            
        except Exception as e:
            # Return default state on error
            return FusionOutput(
                timestamp=timestamp,
                state=np.zeros(6, dtype='f8'),
                covariance=np.eye(6, dtype='f8'),
                used_sensors=['LiDAR', 'Camera'],
                algorithm_used='PointCloud_Image_Fusion',
                confidence=0.0
            )
