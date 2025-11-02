# 1. BASE SENSOR CLASS - Foundation for all sensors
"""
Base Sensor Class - Abstract interface for all sensors
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np
from datetime import datetime

@dataclass
class SensorCapabilities:
    """Describes sensor capabilities and specifications"""
    sensor_type: str  # IMU, GPS, Camera, LiDAR, Radar
    data_rate: float  # Hz
    accuracy: Dict[str, float]  # Accuracy metrics
    latency: float  # ms
    data_format: str  # Format of output data
    coordinate_frame: str  # Reference frame
    failure_modes: list  # Known failure modes
    
@dataclass
class SensorData:
    """Standardized sensor data container"""
    timestamp: float
    sensor_id: str
    sensor_type: str
    data: Any
    covariance: Optional[np.ndarray] = None
    quality_score: float = 1.0  # 0-1, 1 being perfect
    
class BaseSensor(ABC):
    """Abstract base class for all sensors"""
    
    def __init__(self, sensor_id: str, config: Dict[str, Any]):
        self.sensor_id = sensor_id
        self.config = config
        self.is_connected = False
        self.is_active = False
        self.capabilities: Optional[SensorCapabilities] = None
        
    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to sensor"""
        pass
    
    @abstractmethod
    def disconnect(self):
        """Disconnect from sensor"""
        pass
    
    @abstractmethod
    def read_data(self) -> SensorData:
        """Read data from sensor"""
        pass
    
    @abstractmethod
    def get_capabilities(self) -> SensorCapabilities:
        """Return sensor capabilities"""
        pass
    
    @abstractmethod
    def calibrate(self) -> bool:
        """Perform sensor calibration"""
        pass
    
    def health_check(self) -> Dict[str, Any]:
        """Check sensor health status"""
        return {
            "sensor_id": self.sensor_id,
            "connected": self.is_connected,
            "active": self.is_active,
            "timestamp": datetime.now().isoformat()
        }


print("Created: base_sensor.py")
print(base_sensor_code[:500] + "...\n")
