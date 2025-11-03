"""
data_validator.py - Sensor data validation
"""
import numpy as np
from typing import Dict, Any, Optional, List
from dataclasses import dataclass


@dataclass
class ValidationResult:
    """Result of data validation"""
    is_valid: bool
    quality_score: float  # 0-1
    issues: List[str]
    confidence: float  # 0-1


class DataValidator:
    """Validates sensor data for quality and consistency"""
    
    def __init__(self):
        # Validation thresholds
        self.acceleration_max = 50.0  # m/s^2
        self.velocity_max = 100.0  # m/s
        self.position_range = {
            'latitude': (-90, 90),
            'longitude': (-180, 180),
            'altitude': (-1000, 50000)  # meters
        }
        self.covariance_max = 1000.0  # Maximum allowed covariance
        self.timestamp_tolerance = 10.0  # seconds
        self.timestamp_future_tolerance = 5.0  # seconds
        
    def validate(self, sensor_type: str, data: Dict[str, Any], 
                 timestamp: float, reference_time: Optional[float] = None) -> ValidationResult:
        """
        Validate sensor data
        
        Args:
            sensor_type: Type of sensor (IMU, GPS, Camera, etc.)
            data: Sensor data dictionary
            timestamp: Data timestamp
            reference_time: Reference time for timestamp validation
        
        Returns:
            ValidationResult object
        """
        issues = []
        quality_score = 1.0
        
        # Validate timestamp
        if reference_time is not None:
            time_diff = abs(timestamp - reference_time)
            if time_diff > self.timestamp_tolerance:
                issues.append(f"Timestamp too old: {time_diff:.2f}s difference")
                quality_score *= 0.5
            
            if timestamp > reference_time + self.timestamp_future_tolerance:
                issues.append(f"Timestamp in future: {timestamp - reference_time:.2f}s ahead")
                quality_score *= 0.3
        
        # Sensor-specific validation
        if sensor_type == "IMU":
            result = self._validate_imu(data, timestamp)
            issues.extend(result.issues)
            quality_score = min(quality_score, result.quality_score)
        
        elif sensor_type == "GPS":
            result = self._validate_gps(data, timestamp)
            issues.extend(result.issues)
            quality_score = min(quality_score, result.quality_score)
        
        elif sensor_type == "Camera":
            result = self._validate_camera(data, timestamp)
            issues.extend(result.issues)
            quality_score = min(quality_score, result.quality_score)
        
        elif sensor_type == "LiDAR":
            result = self._validate_lidar(data, timestamp)
            issues.extend(result.issues)
            quality_score = min(quality_score, result.quality_score)
        
        elif sensor_type == "Radar":
            result = self._validate_radar(data, timestamp)
            issues.extend(result.issues)
            quality_score = min(quality_score, result.quality_score)
        
        # Calculate confidence
        confidence = quality_score if not issues else quality_score * 0.7
        
        return ValidationResult(
            is_valid=len(issues) == 0,
            quality_score=max(0.0, quality_score),
            issues=issues,
            confidence=max(0.0, confidence)
        )
    
    def _validate_imu(self, data: Dict[str, Any], timestamp: float) -> ValidationResult:
        """Validate IMU data"""
        issues = []
        quality_score = 1.0
        
        # Check acceleration
        if 'acceleration' in data:
            accel = np.array(data['acceleration'])
            accel_magnitude = np.linalg.norm(accel)
            
            if accel_magnitude > self.acceleration_max:
                issues.append(f"Acceleration too high: {accel_magnitude:.2f} m/s^2")
                quality_score *= 0.6
            
            if np.any(np.isnan(accel)) or np.any(np.isinf(accel)):
                issues.append("NaN or Inf in acceleration")
                quality_score = 0.0
        
        # Check gyroscope
        if 'gyroscope' in data:
            gyro = np.array(data['gyroscope'])
            if np.any(np.isnan(gyro)) or np.any(np.isinf(gyro)):
                issues.append("NaN or Inf in gyroscope")
                quality_score = 0.0
        
        return ValidationResult(
            is_valid=len(issues) == 0,
            quality_score=quality_score,
            issues=issues,
            confidence=quality_score
        )
    
    def _validate_gps(self, data: Dict[str, Any], timestamp: float) -> ValidationResult:
        """Validate GPS data"""
        issues = []
        quality_score = 1.0
        
        if 'position' in data:
            pos = np.array(data['position'])
            lat, lon, alt = pos[0], pos[1], pos[2] if len(pos) > 2 else 0.0
            
            # Check latitude
            if not (self.position_range['latitude'][0] <= lat <= self.position_range['latitude'][1]):
                issues.append(f"Invalid latitude: {lat}")
                quality_score = 0.0
            
            # Check longitude
            if not (self.position_range['longitude'][0] <= lon <= self.position_range['longitude'][1]):
                issues.append(f"Invalid longitude: {lon}")
                quality_score = 0.0
            
            # Check altitude
            if not (self.position_range['altitude'][0] <= alt <= self.position_range['altitude'][1]):
                issues.append(f"Suspicious altitude: {alt}")
                quality_score *= 0.8
        
        # Check number of satellites
        if 'satellites' in data:
            sats = data['satellites']
            if sats < 4:
                issues.append(f"Low satellite count: {sats}")
                quality_score *= 0.7
        
        # Check HDOP
        if 'hdop' in data:
            hdop = data['hdop']
            if hdop > 2.0:
                issues.append(f"High HDOP: {hdop}")
                quality_score *= 0.8
        
        return ValidationResult(
            is_valid=len(issues) == 0,
            quality_score=quality_score,
            issues=issues,
            confidence=quality_score
        )
    
    def _validate_camera(self, data: Dict[str, Any], timestamp: float) -> ValidationResult:
        """Validate camera data"""
        issues = []
        quality_score = 1.0
        
        if 'image' in data:
            image = data['image']
            if not isinstance(image, np.ndarray):
                issues.append("Image is not a numpy array")
                quality_score = 0.0
            elif len(image.shape) != 3 or image.shape[2] != 3:
                issues.append(f"Invalid image shape: {image.shape}")
                quality_score = 0.0
            elif np.any(image > 255) or np.any(image < 0):
                issues.append("Image values out of range [0, 255]")
                quality_score *= 0.5
        
        return ValidationResult(
            is_valid=len(issues) == 0,
            quality_score=quality_score,
            issues=issues,
            confidence=quality_score
        )
    
    def _validate_lidar(self, data: Dict[str, Any], timestamp: float) -> ValidationResult:
        """Validate LiDAR data"""
        issues = []
        quality_score = 1.0
        
        if 'point_cloud' in data:
            pc = data['point_cloud']
            if not isinstance(pc, np.ndarray):
                issues.append("Point cloud is not a numpy array")
                quality_score = 0.0
            elif len(pc.shape) != 2 or pc.shape[1] != 3:
                issues.append(f"Invalid point cloud shape: {pc.shape}")
                quality_score = 0.0
            elif pc.shape[0] == 0:
                issues.append("Empty point cloud")
                quality_score = 0.0
        
        return ValidationResult(
            is_valid=len(issues) == 0,
            quality_score=quality_score,
            issues=issues,
            confidence=quality_score
        )
    
    def _validate_radar(self, data: Dict[str, Any], timestamp: float) -> ValidationResult:
        """Validate radar data"""
        issues = []
        quality_score = 1.0
        
        if 'detections' in data:
            detections = data['detections']
            if not isinstance(detections, list):
                issues.append("Detections is not a list")
                quality_score = 0.0
            elif len(detections) == 0:
                issues.append("No detections")
                quality_score *= 0.9  # Not necessarily invalid
        
        return ValidationResult(
            is_valid=len(issues) == 0,
            quality_score=quality_score,
            issues=issues,
            confidence=quality_score
        )
