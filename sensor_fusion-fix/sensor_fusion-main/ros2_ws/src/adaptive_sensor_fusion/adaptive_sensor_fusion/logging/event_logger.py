"""
event_logger.py - Event logging system
"""
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import json
from queue import Queue
import threading


class EventLogger:
    """Logs discrete events (sensor failures, algorithm changes, etc.)"""
    
    def __init__(self, log_dir: str = "logs", log_file: Optional[str] = None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True, parents=True)
        
        if log_file is None:
            self.log_file = self.log_dir / f"events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        else:
            self.log_file = Path(log_file)
        
        self.logger = logging.getLogger(__name__)
        self.event_queue = Queue()
        self.is_logging = True
        
        # Start background thread for file writing
        self.write_thread = threading.Thread(target=self._write_worker, daemon=True)
        self.write_thread.start()
        
        self.logger.info(f"Event logger initialized: {self.log_file}")
    
    def log_event(self, event_type: str, event_data: Dict[str, Any], 
                  severity: str = "INFO") -> None:
        """
        Log an event
        
        Args:
            event_type: Type of event (e.g., 'sensor_connected', 'algorithm_changed')
            event_data: Dictionary containing event-specific data
            severity: Event severity (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        event = {
            "timestamp": datetime.now().isoformat(),
            "severity": severity,
            "type": event_type,
            "data": event_data
        }
        
        self.event_queue.put(event)
        self.logger.log(
            getattr(logging, severity, logging.INFO),
            f"Event: {event_type} - {event_data}"
        )
    
    def log_sensor_event(self, sensor_id: str, event_type: str, 
                        details: Dict[str, Any] = None) -> None:
        """Log sensor-specific event"""
        self.log_event(
            f"sensor_{event_type}",
            {"sensor_id": sensor_id, **(details or {})},
            severity="INFO"
        )
    
    def log_algorithm_event(self, old_algorithm: str, new_algorithm: str,
                           reason: str = None) -> None:
        """Log algorithm change event"""
        self.log_event(
            "algorithm_changed",
            {
                "old_algorithm": old_algorithm,
                "new_algorithm": new_algorithm,
                "reason": reason
            },
            severity="INFO"
        )
    
    def log_error(self, component: str, error_msg: str, 
                 error_details: Dict[str, Any] = None) -> None:
        """Log error event"""
        self.log_event(
            "error",
            {
                "component": component,
                "error": error_msg,
                **(error_details or {})
            },
            severity="ERROR"
        )
    
    def _write_worker(self):
        """Background thread that writes events to file"""
        with open(self.log_file, 'a') as f:
            while self.is_logging:
                try:
                    event = self.event_queue.get(timeout=1.0)
                    f.write(json.dumps(event) + '\n')
                    f.flush()
                except:
                    continue
    
    def close(self):
        """Stop logging and flush remaining events"""
        self.is_logging = False
        self.write_thread.join(timeout=5.0)
        
        # Flush remaining events
        while not self.event_queue.empty():
            try:
                event = self.event_queue.get_nowait()
                with open(self.log_file, 'a') as f:
                    f.write(json.dumps(event) + '\n')
            except:
                break
        
        self.logger.info(f"Event logger closed: {self.log_file}")
