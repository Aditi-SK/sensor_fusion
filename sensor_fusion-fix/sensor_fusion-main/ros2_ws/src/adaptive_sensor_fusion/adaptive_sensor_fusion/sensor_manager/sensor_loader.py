# 3. SENSOR LOADER - Dynamic sensor loading with hot-plug support
"""
Sensor Loader - Dynamic loading and hot-plug detection
"""
import importlib
import os
from typing import Dict, Optional, Callable, List
import logging
from pathlib import Path
import importlib.util

class SensorLoader:
    """Dynamically loads sensor drivers and handles hot-plug events"""
    
    def __init__(self, drivers_path: Optional[str] = None):
        # Use package-relative path if not specified
        if drivers_path is None:
            import adaptive_sensor_fusion.drivers as drivers_module
            self.drivers_path = Path(drivers_module.__file__).parent
        else:
            self.drivers_path = Path(drivers_path)
        self.driver_modules = {}
        self.sensor_type_mapping = {}
        self.logger = logging.getLogger(__name__)
        self._discover_drivers()
        
    def _discover_drivers(self):
        """Discover all available sensor drivers"""
        if not self.drivers_path.exists():
            self.logger.warning(f"Drivers path {self.drivers_path} does not exist")
            return
            
        for file in self.drivers_path.glob("*_driver.py"):
            if file.stem == "__init__":
                continue
            driver_name = file.stem
            try:
                module = importlib.import_module(f"adaptive_sensor_fusion.drivers.{driver_name}")
                self.driver_modules[driver_name] = module
                
                # Get sensor type from module
                if hasattr(module, "SENSOR_TYPE"):
                    self.sensor_type_mapping[module.SENSOR_TYPE] = driver_name
                    
                self.logger.info(f"✓ Loaded driver: {driver_name}")
            except Exception as e:
                self.logger.error(f"✗ Failed to load {driver_name}: {e}")
    
    def get_driver_for_type(self, sensor_type: str):
        """Get driver module for a sensor type"""
        driver_name = self.sensor_type_mapping.get(sensor_type)
        if driver_name:
            return self.driver_modules.get(driver_name)
        return None
    
    def instantiate_sensor(self, sensor_type: str, sensor_id: str, config: Dict):
        """Create sensor instance from driver"""
        driver = self.get_driver_for_type(sensor_type)
        if not driver:
            raise ValueError(f"No driver found for sensor type: {sensor_type}")
        
        # Assume each driver has a create_sensor function
        if hasattr(driver, "create_sensor"):
            return driver.create_sensor(sensor_id, config)
        else:
            raise AttributeError(f"Driver {sensor_type} missing create_sensor function")
    
    def detect_connected_sensors(self) -> List[Dict]:
        """Detect sensors connected to the system"""
        # This would interface with USB, Serial, Network detection
        # Placeholder implementation
        detected = []
        
        for driver_name, module in self.driver_modules.items():
            if hasattr(module, "detect_devices"):
                devices = module.detect_devices()
                detected.extend(devices)
        
        return detected
    
    def get_available_drivers(self) -> List[str]:
        """Get list of available driver names"""
        return list(self.driver_modules.keys())
