# 2. SENSOR REGISTRY - Manages all connected sensors
"""
Sensor Registry - Central registry for all connected sensors
"""
from typing import Dict, List, Optional, Any
from threading import Lock
import logging

class SensorRegistry:
    """Thread-safe registry for managing connected sensors"""
    
    def __init__(self):
        self.sensors: Dict[str, Any] = {}
        self._lock = Lock()
        self.logger = logging.getLogger(__name__)
        
    def register_sensor(self, sensor_id: str, sensor_obj) -> bool:
        """Register a new sensor"""
        with self._lock:
            if sensor_id in self.sensors:
                self.logger.warning(f"Sensor {sensor_id} already registered")
                return False
            self.sensors[sensor_id] = {
                "object": sensor_obj,
                "capabilities": sensor_obj.get_capabilities(),
                "status": "registered"
            }
            self.logger.info(f"✓ Registered sensor: {sensor_id}")
            return True
    
    def unregister_sensor(self, sensor_id: str) -> bool:
        """Unregister a sensor"""
        with self._lock:
            if sensor_id not in self.sensors:
                return False
            sensor = self.sensors[sensor_id]["object"]
            if sensor.is_connected:
                sensor.disconnect()
            del self.sensors[sensor_id]
            self.logger.info(f"✓ Unregistered sensor: {sensor_id}")
            return True
    
    def get_sensor(self, sensor_id: str):
        """Get sensor object by ID"""
        with self._lock:
            return self.sensors.get(sensor_id, {}).get("object")
    
    def get_all_sensors(self) -> List[str]:
        """Get list of all registered sensor IDs"""
        with self._lock:
            return list(self.sensors.keys())
    
    def get_sensors_by_type(self, sensor_type: str) -> List[str]:
        """Get all sensors of a specific type"""
        with self._lock:
            return [
                sid for sid, info in self.sensors.items()
                if info["capabilities"].sensor_type == sensor_type
            ]
    
    def get_sensor_capabilities(self, sensor_id: str):
        """Get capabilities of a specific sensor"""
        with self._lock:
            return self.sensors.get(sensor_id, {}).get("capabilities")
    
    def get_active_sensors(self) -> List[str]:
        """Get all currently active sensors"""
        with self._lock:
            return [
                sid for sid, info in self.sensors.items()
                if info["object"].is_active
            ]
    
    def health_check_all(self) -> Dict[str, Any]:
        """Perform health check on all sensors"""
        with self._lock:
            return {
                sid: info["object"].health_check()
                for sid, info in self.sensors.items()
            }


print("Created: sensor_registry.py\n")


