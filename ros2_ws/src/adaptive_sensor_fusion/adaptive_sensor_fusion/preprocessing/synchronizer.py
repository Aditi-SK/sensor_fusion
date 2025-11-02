"""
synchronizer.py - Time synchronization for multi-sensor data
"""
import numpy as np
from collections import deque
from typing import Dict, List, Optional
import threading

class MultiSensorSynchronizer:
    """Synchronizes data from multiple sensors with different rates"""
    
    def __init__(self, time_tolerance_ms: float = 50.0):
        self.time_tolerance = time_tolerance_ms / 1000.0  # Convert to seconds
        self.buffers: Dict[str, deque] = {}
        self.lock = threading.Lock()
        
    def add_sensor_stream(self, sensor_id: str, buffer_size: int = 100):
        """Register a new sensor stream"""
        with self.lock:
            self.buffers[sensor_id] = deque(maxlen=buffer_size)
    
    def push_data(self, sensor_id: str, sensor_data):
        """Add new sensor data to buffer"""
        with self.lock:
            if sensor_id not in self.buffers:
                self.add_sensor_stream(sensor_id)
            self.buffers[sensor_id].append(sensor_data)
    
    def get_synchronized_data(self, reference_time: float) -> Dict:
        """Get synchronized data from all sensors at reference time"""
        with self.lock:
            synchronized = {}
            
            for sensor_id, buffer in self.buffers.items():
                closest_data = None
                min_time_diff = float('inf')
                
                for data in buffer:
                    time_diff = abs(data.timestamp - reference_time)
                    if time_diff < min_time_diff:
                        min_time_diff = time_diff
                        closest_data = data
                
                # Only include if within tolerance
                if closest_data and min_time_diff <= self.time_tolerance:
                    synchronized[sensor_id] = closest_data
            
            return synchronized
    
    def interpolate_data(self, sensor_id: str, target_time: float):
        """Interpolate sensor data to target time"""
        with self.lock:
            buffer = self.buffers.get(sensor_id, [])
            if len(buffer) < 2:
                return None
            
            # Find bracketing data points
            before, after = None, None
            for i in range(len(buffer) - 1):
                if buffer[i].timestamp <= target_time <= buffer[i+1].timestamp:
                    before, after = buffer[i], buffer[i+1]
                    break
            
            if not before or not after:
                return None
            
            # Linear interpolation
            alpha = (target_time - before.timestamp) / (after.timestamp - before.timestamp)
            interpolated_data = before.data * (1 - alpha) + after.data * alpha
            
            return interpolated_data
