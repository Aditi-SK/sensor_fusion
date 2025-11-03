"""
synchronizer.py - Time synchronization for multi-sensor data
"""
import numpy as np
from collections import deque
from typing import Dict, List, Optional, Any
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
    
    def get_synchronized_data(self, reference_time: float) -> Dict[str, Any]:
        """Get synchronized data from all sensors at reference time"""
        with self.lock:
            synchronized = {}
            
            for sensor_id, buffer in self.buffers.items():
                if not buffer:
                    continue
                    
                closest_data = None
                min_time_diff = float('inf')
                
                for data in buffer:
                    # Handle both dict and object with timestamp attribute
                    if isinstance(data, dict):
                        timestamp = data.get('timestamp', 0.0)
                    elif hasattr(data, 'timestamp'):
                        timestamp = data.timestamp
                    else:
                        continue
                    
                    time_diff = abs(timestamp - reference_time)
                    if time_diff < min_time_diff:
                        min_time_diff = time_diff
                        closest_data = data
                
                # Only include if within tolerance
                if closest_data and min_time_diff <= self.time_tolerance:
                    synchronized[sensor_id] = closest_data
            
            return synchronized
    
    def interpolate_data(self, sensor_id: str, target_time: float) -> Optional[Any]:
        """Interpolate sensor data to target time"""
        with self.lock:
            buffer = self.buffers.get(sensor_id, [])
            if len(buffer) < 2:
                return None
            
            # Extract timestamps and find bracketing points
            timestamps = []
            for data in buffer:
                if isinstance(data, dict):
                    timestamps.append(data.get('timestamp', 0.0))
                elif hasattr(data, 'timestamp'):
                    timestamps.append(data.timestamp)
                else:
                    continue
            
            if len(timestamps) < 2:
                return None
            
            # Find bracketing data points
            before_idx, after_idx = None, None
            for i in range(len(buffer) - 1):
                ts_before = timestamps[i]
                ts_after = timestamps[i+1]
                if ts_before <= target_time <= ts_after:
                    before_idx, after_idx = i, i+1
                    break
            
            if before_idx is None or after_idx is None:
                return None
            
            before = buffer[before_idx]
            after = buffer[after_idx]
            ts_before = timestamps[before_idx]
            ts_after = timestamps[after_idx]
            
            # Linear interpolation (for numeric data only)
            if ts_after == ts_before:
                return before
            
            alpha = (target_time - ts_before) / (ts_after - ts_before)
            
            # Try to interpolate if data is numeric
            if isinstance(before, dict) and isinstance(after, dict):
                interpolated = {}
                for key in set(before.keys()) & set(after.keys()):
                    if isinstance(before[key], (int, float, np.number)) and \
                       isinstance(after[key], (int, float, np.number)):
                        interpolated[key] = before[key] * (1 - alpha) + after[key] * alpha
                    else:
                        interpolated[key] = before[key] if alpha < 0.5 else after[key]
                return interpolated
            
            # Fallback: return closest data
            return before if alpha < 0.5 else after
