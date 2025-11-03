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
import numpy as np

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
        """Log high-frequency sensor data to HDF5 with chunking"""
        try:
            # Convert data to numpy array if needed
            if not isinstance(data, np.ndarray):
                data = np.asarray(data, dtype='f8')
            else:
                data = np.asarray(data, dtype='f8')
            
            # Flatten if needed
            if len(data.shape) == 0:
                data = data.reshape(1)
            
            sensor_group_path = f"{sensor_id}"
            ts_path = f"{sensor_group_path}/timestamps"
            data_path = f"{sensor_group_path}/data"
            
            if sensor_group_path not in self.hdf5_file:
                # Create group
                group = self.hdf5_file.create_group(sensor_group_path)
                
                # Create datasets with chunking for better performance
                chunk_size = min(100, max(10, data.size))
                group.create_dataset(
                    "timestamps",
                    shape=(0,),
                    maxshape=(None,),
                    dtype='f8',
                    chunks=(chunk_size,),
                    compression='gzip',
                    compression_opts=4
                )
                
                # Determine data shape
                data_shape = data.shape
                maxshape = (None,) + data_shape
                chunks = (chunk_size,) + data_shape
                
                group.create_dataset(
                    "data",
                    shape=(0,) + data_shape,
                    maxshape=maxshape,
                    dtype='f8',
                    chunks=chunks,
                    compression='gzip',
                    compression_opts=4
                )
            
            # Append data
            ts_dataset = self.hdf5_file[ts_path]
            data_dataset = self.hdf5_file[data_path]
            
            current_size = ts_dataset.shape[0]
            
            # Resize and append
            ts_dataset.resize((current_size + 1,))
            ts_dataset[current_size] = float(timestamp)
            
            data_dataset.resize((current_size + 1,) + data_dataset.shape[1:])
            data_dataset[current_size] = data
            
            # Flush periodically (every 100 entries)
            if current_size % 100 == 0:
                self.hdf5_file.flush()
                
        except Exception as e:
            self.logger.error(f'Failed to log sensor data for {sensor_id}: {e}', exc_info=True)
    
    def log_fusion_output(self, fusion_output):
        """Log fusion algorithm output with chunking"""
        try:
            import numpy as np
            
            # Convert to numpy arrays if needed
            state = np.asarray(fusion_output.state, dtype='f8').flatten()
            covariance = np.asarray(fusion_output.covariance, dtype='f8')
            
            group_name = f"fusion/{fusion_output.algorithm_used}"
            
            if group_name not in self.hdf5_file:
                # Create group
                group = self.hdf5_file.create_group(group_name)
                
                # Create datasets with chunking
                chunk_size = min(100, max(10, state.size))
                
                group.create_dataset(
                    "timestamps",
                    shape=(0,),
                    maxshape=(None,),
                    dtype='f8',
                    chunks=(chunk_size,),
                    compression='gzip',
                    compression_opts=4
                )
                
                state_dim = len(state)
                group.create_dataset(
                    "states",
                    shape=(0, state_dim),
                    maxshape=(None, state_dim),
                    dtype='f8',
                    chunks=(chunk_size, state_dim),
                    compression='gzip',
                    compression_opts=4
                )
                
                # Store covariance as well
                cov_shape = covariance.shape
                group.create_dataset(
                    "covariances",
                    shape=(0,) + cov_shape,
                    maxshape=(None,) + cov_shape,
                    dtype='f8',
                    chunks=(chunk_size,) + cov_shape,
                    compression='gzip',
                    compression_opts=4
                )
                
                # Store metadata
                group.attrs['algorithm'] = fusion_output.algorithm_used
                group.attrs['sensors'] = ','.join(fusion_output.used_sensors)
            
            ts_ds = self.hdf5_file[f"{group_name}/timestamps"]
            state_ds = self.hdf5_file[f"{group_name}/states"]
            cov_ds = self.hdf5_file[f"{group_name}/covariances"]
            
            current_size = ts_ds.shape[0]
            
            # Resize and append
            ts_ds.resize((current_size + 1,))
            ts_ds[current_size] = float(fusion_output.timestamp)
            
            state_ds.resize((current_size + 1, state_ds.shape[1]))
            state_ds[current_size] = state
            
            cov_ds.resize((current_size + 1,) + cov_ds.shape[1:])
            cov_ds[current_size] = covariance
            
            # Flush periodically
            if current_size % 100 == 0:
                self.hdf5_file.flush()
                
        except Exception as e:
            self.logger.error(f'Failed to log fusion output: {e}', exc_info=True)
    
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
            json.dump(self.metadata, f, indent=2)
        
        self.hdf5_file.close()
        self.logger.info(f"✓ Logs saved to {self.session_dir}")
