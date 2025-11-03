"""
kalman_filter.py - Kalman Filter utilities and helper functions
"""
import numpy as np
from typing import Tuple, Optional

def compute_kalman_gain(P: np.ndarray, H: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Compute Kalman gain K = P * H^T * (H * P * H^T + R)^(-1)
    
    Args:
        P: State covariance matrix (n x n)
        H: Measurement matrix (m x n)
        R: Measurement noise covariance (m x m)
    
    Returns:
        Kalman gain matrix (n x m)
    """
    # Innovation covariance
    S = H @ P @ H.T + R
    
    # Check for singular matrix
    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        # Use pseudo-inverse if singular
        S_inv = np.linalg.pinv(S)
    
    # Kalman gain
    K = P @ H.T @ S_inv
    
    return K


def predict_step(x: np.ndarray, P: np.ndarray, F: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform Kalman filter prediction step
    
    Args:
        x: State vector (n,)
        P: State covariance (n x n)
        F: State transition matrix (n x n)
        Q: Process noise covariance (n x n)
    
    Returns:
        Predicted state and covariance (x_pred, P_pred)
    """
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    
    # Ensure P is symmetric and positive semi-definite
    P_pred = (P_pred + P_pred.T) / 2.0
    
    return x_pred, P_pred


def update_step(x_pred: np.ndarray, P_pred: np.ndarray, 
                z: np.ndarray, H: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform Kalman filter update step
    
    Args:
        x_pred: Predicted state vector (n,)
        P_pred: Predicted state covariance (n x n)
        z: Measurement vector (m,)
        H: Measurement matrix (m x n)
        R: Measurement noise covariance (m x m)
    
    Returns:
        Updated state, covariance, and innovation (x_updated, P_updated, innovation)
    """
    # Innovation
    innovation = z - H @ x_pred
    
    # Innovation covariance
    S = H @ P_pred @ H.T + R
    
    # Kalman gain
    K = compute_kalman_gain(P_pred, H, R)
    
    # Update state and covariance
    x_updated = x_pred + K @ innovation
    P_updated = (np.eye(len(x_pred)) - K @ H) @ P_pred
    
    # Ensure P is symmetric and positive semi-definite
    P_updated = (P_updated + P_updated.T) / 2.0
    
    # Add small value to diagonal to ensure positive definiteness
    P_updated += np.eye(len(x_updated)) * 1e-6
    
    return x_updated, P_updated, innovation


def normalize_angle(angle: float) -> float:
    """
    Normalize angle to [-pi, pi]
    
    Args:
        angle: Angle in radians
    
    Returns:
        Normalized angle in [-pi, pi]
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


def normalize_angles(angles: np.ndarray) -> np.ndarray:
    """
    Normalize array of angles to [-pi, pi]
    
    Args:
        angles: Array of angles in radians
    
    Returns:
        Normalized angles
    """
    return np.array([normalize_angle(a) for a in angles])


def compute_innovation_covariance(H: np.ndarray, P: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Compute innovation covariance S = H * P * H^T + R
    
    Args:
        H: Measurement matrix (m x n)
        P: State covariance (n x n)
        R: Measurement noise covariance (m x m)
    
    Returns:
        Innovation covariance matrix (m x m)
    """
    return H @ P @ H.T + R


def validate_covariance_matrix(P: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """
    Validate and fix covariance matrix to ensure it's symmetric and positive semi-definite
    
    Args:
        P: Covariance matrix
        epsilon: Small value to add to diagonal for numerical stability
    
    Returns:
        Validated and fixed covariance matrix
    """
    # Ensure symmetry
    P = (P + P.T) / 2.0
    
    # Ensure positive semi-definite
    eigenvalues, eigenvectors = np.linalg.eigh(P)
    eigenvalues = np.maximum(eigenvalues, epsilon)
    P = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    
    return P


def compute_mahalanobis_distance(innovation: np.ndarray, S: np.ndarray) -> float:
    """
    Compute Mahalanobis distance for outlier detection
    
    Args:
        innovation: Innovation vector (z - H * x_pred)
        S: Innovation covariance matrix
    
    Returns:
        Mahalanobis distance
    """
    try:
        S_inv = np.linalg.inv(S)
        distance = np.sqrt(innovation.T @ S_inv @ innovation)
        return float(distance)
    except np.linalg.LinAlgError:
        # Return large value if singular
        return 1e6
