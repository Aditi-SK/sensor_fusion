"""
data_logger.py - Multi-tier logging system
"""
import h5py
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Any, Dict
import threading
from queue import Queue

class DataLogger:
    """Multi-tier logging system for sensor data"""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.log_dir / self.session_id
        self.session_dir.mkdir(exist_ok=True)
        
        # HDF5 for high-frequency data
        self.hdf5_file = h5py.File(
            self.session_dir / "sensor_data.h5", 'w'
        )
        
        # JSON for metadata and events
        self.event_queue = Queue()
        self.metadata = {
            "session_id": self.session_id,
            "start_time": datetime.now().isoformat(),
            "sensors": []
        }
        
        self.logger = logging.getLogger(__name__)
        self.is_logging = True
        
        # Start event logging thread
        self.event_thread = threading.Thread(target=self._event_logger_worker)
        self.event_thread.start()
    
    def log_sensor_data(self, sensor_id: str, timestamp: float, data: Any):
        """Log high-frequency sensor data to HDF5"""
        if sensor_id not in self.hdf5_file:
            # Create dataset for new sensor
            self.hdf5_file.create_dataset(
                f"{sensor_id}/timestamps",
                (0,), maxshape=(None,), dtype='f8'
            )
            self.hdf5_file.create_dataset(
                f"{sensor_id}/data",
                (0,) + data.shape if hasattr(data, 'shape') else (0,),
                maxshape=(None,) + (data.shape if hasattr(data, 'shape') else ()),
                dtype='f8'
            )
        
        # Append data
        ts_dataset = self.hdf5_file[f"{sensor_id}/timestamps"]
        data_dataset = self.hdf5_file[f"{sensor_id}/data"]
        
        ts_dataset.resize((ts_dataset.shape[0] + 1,))
        ts_dataset[-1] = timestamp
        
        data_dataset.resize((data_dataset.shape[0] + 1,) + data_dataset.shape[1:])
        data_dataset[-1] = data
    
    def log_fusion_output(self, fusion_output):
        """Log fusion algorithm output"""
        group_name = f"fusion/{fusion_output.algorithm_used}"
        
        if group_name not in self.hdf5_file:
            self.hdf5_file.create_group(group_name)
            self.hdf5_file[group_name].create_dataset(
                "timestamps", (0,), maxshape=(None,), dtype='f8'
            )
            self.hdf5_file[group_name].create_dataset(
                "states", (0, len(fusion_output.state)),
                maxshape=(None, len(fusion_output.state)), dtype='f8'
            )
        
        ts_ds = self.hdf5_file[f"{group_name}/timestamps"]
        state_ds = self.hdf5_file[f"{group_name}/states"]
        
        ts_ds.resize((ts_ds.shape[0] + 1,))
        ts_ds[-1] = fusion_output.timestamp
        
        state_ds.resize((state_ds.shape[0] + 1, state_ds.shape[1]))
        state_ds[-1] = fusion_output.state
    
    def log_event(self, event_type: str, data: Dict):
        """Log discrete events (sensor failures, algorithm changes)"""
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": event_type,
            "data": data
        }
        self.event_queue.put(event)
    
    def _event_logger_worker(self):
        """Background thread for event logging"""
        events_file = self.session_dir / "events.jsonl"
        
        with open(events_file, 'w') as f:
            while self.is_logging:
                try:
                    event = self.event_queue.get(timeout=1.0)
                    f.write(json.dumps(event) + '\n')
                    f.flush()
                except:
                    continue
    
    def close(self):
        """Close all log files"""
        self.is_logging = False
        self.event_thread.join()
        
        # Save metadata
        with open(self.session_dir / "metadata.json", 'w') as f:
            json.dumps(self.metadata, f, indent=2)
        
        self.hdf5_file.close()
        self.logger.info(f"✓ Logs saved to {self.session_dir}")
