# 5. ALGORITHM SELECTOR - Adaptive algorithm selection
"""
Algorithm Selector - Intelligent selection of fusion algorithms
"""
import logging
from typing import List, Dict, Optional, Set
from dataclasses import dataclass

@dataclass
class AlgorithmMetadata:
    """Metadata for a fusion algorithm"""
    name: str
    required_sensors: Set[str]
    optional_sensors: Set[str]
    computational_cost: float  # Relative cost 0-1
    accuracy_rating: float  # Expected accuracy 0-1
    latency: float  # Expected latency in ms
    environmental_robustness: Dict[str, float]  # Robustness in different conditions

class AlgorithmSelector:
    """Selects optimal fusion algorithm based on sensor configuration"""
    
    def __init__(self, algorithm_mapping_path: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        self.algorithm_database = self._build_algorithm_database()
        self.current_algorithm = None
        self.performance_history = {}
        
    def _build_algorithm_database(self) -> Dict[str, AlgorithmMetadata]:
        """Build database of available algorithms"""
        return {
            "EKF_IMU_GPS": AlgorithmMetadata(
                name="EKF_IMU_GPS",
                required_sensors={"IMU", "GPS"},
                optional_sensors=set(),
                computational_cost=0.3,
                accuracy_rating=0.85,
                latency=5.0,
                environmental_robustness={
                    "clear": 0.9,
                    "rain": 0.85,
                    "fog": 0.8,
                    "night": 0.85
                }
            ),
            "Hungarian_CameraRadar": AlgorithmMetadata(
                name="Hungarian_CameraRadar",
                required_sensors={"Camera", "Radar"},
                optional_sensors=set(),
                computational_cost=0.6,
                accuracy_rating=0.9,
                latency=15.0,
                environmental_robustness={
                    "clear": 0.95,
                    "rain": 0.8,
                    "fog": 0.7,
                    "night": 0.85
                }
            ),
            "PointCloud_Image_Fusion": AlgorithmMetadata(
                name="PointCloud_Image_Fusion",
                required_sensors={"LiDAR", "Camera"},
                optional_sensors=set(),
                computational_cost=0.8,
                accuracy_rating=0.92,
                latency=25.0,
                environmental_robustness={
                    "clear": 0.95,
                    "rain": 0.75,
                    "fog": 0.6,
                    "night": 0.9
                }
            ),
            "MultiModal_Full": AlgorithmMetadata(
                name="MultiModal_Full",
                required_sensors={"IMU", "GPS"},
                optional_sensors={"Camera", "LiDAR", "Radar"},
                computational_cost=0.9,
                accuracy_rating=0.95,
                latency=30.0,
                environmental_robustness={
                    "clear": 0.98,
                    "rain": 0.9,
                    "fog": 0.85,
                    "night": 0.92
                }
            )
        }
    
    def select_algorithm(self, 
                        available_sensors: List[str], 
                        context: Optional[Dict] = None) -> str:
        """
        Select optimal algorithm based on available sensors and context
        
        Args:
            available_sensors: List of currently active sensor types
            context: Environmental context (weather, lighting, etc.)
        
        Returns:
            Name of selected algorithm
        """
        sensor_set = set(available_sensors)
        candidates = []
        
        # Find algorithms that can work with available sensors
        for algo_name, metadata in self.algorithm_database.items():
            if metadata.required_sensors.issubset(sensor_set):
                candidates.append((algo_name, metadata))
        
        if not candidates:
            self.logger.warning(f"No algorithm found for sensors: {available_sensors}")
            return None
        
        # Score each candidate
        scores = []
        for algo_name, metadata in candidates:
            score = self._calculate_algorithm_score(metadata, sensor_set, context)
            scores.append((algo_name, score))
        
        # Select best algorithm
        best_algo = max(scores, key=lambda x: x[1])
        selected_algorithm = best_algo[0]
        
        if selected_algorithm != self.current_algorithm:
            self.logger.info(f"🔄 Algorithm switched: {self.current_algorithm} → {selected_algorithm}")
            self.current_algorithm = selected_algorithm
        
        return selected_algorithm
    
    def _calculate_algorithm_score(self, 
                                   metadata: AlgorithmMetadata, 
                                   sensor_set: Set[str],
                                   context: Optional[Dict]) -> float:
        """Calculate score for an algorithm"""
        score = 0.0
        
        # Base score from accuracy
        score += metadata.accuracy_rating * 0.4
        
        # Bonus for using more sensors
        available_optional = metadata.optional_sensors.intersection(sensor_set)
        sensor_coverage = len(available_optional) / max(len(metadata.optional_sensors), 1)
        score += sensor_coverage * 0.2
        
        # Penalty for computational cost
        score += (1.0 - metadata.computational_cost) * 0.2
        
        # Environmental robustness
        if context and "environment" in context:
            env = context["environment"]
            robustness = metadata.environmental_robustness.get(env, 0.5)
            score += robustness * 0.2
        else:
            score += 0.15
        
        return score
    
    def get_algorithm_metadata(self, algorithm_name: str) -> Optional[AlgorithmMetadata]:
        """Get metadata for a specific algorithm"""
        return self.algorithm_database.get(algorithm_name)
    
    def add_algorithm(self, metadata: AlgorithmMetadata):
        """Add new algorithm to database"""
        self.algorithm_database[metadata.name] = metadata
        self.logger.info(f"✓ Added algorithm: {metadata.name}")
    
    def update_performance_history(self, algorithm_name: str, performance: float):
        """Update performance history for adaptive learning"""
        if algorithm_name not in self.performance_history:
            self.performance_history[algorithm_name] = []
        self.performance_history[algorithm_name].append(performance)
        
        # Keep last 100 performance measurements
        if len(self.performance_history[algorithm_name]) > 100:
            self.performance_history[algorithm_name] = self.performance_history[algorithm_name][-100:]

print("Created: algorithm_selector.py\n")
print("Algorithm Selector Features:")
print("  • Context-aware algorithm selection")
print("  • Multi-criteria scoring (accuracy, cost, robustness)")
print("  • Dynamic algorithm switching")
print("  • Performance tracking and learning\n")
