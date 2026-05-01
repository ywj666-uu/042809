import numpy as np
from typing import Tuple, Optional, Dict


class VectorizedSignalProcessor:
    def __init__(self, history_size: int = 20, sample_rate: float = 30.0):
        self.history_size = history_size
        self.sample_rate = sample_rate
        
        self.position_history = np.zeros((history_size, 2), dtype=np.float64)
        self.velocity_history = np.zeros((history_size, 2), dtype=np.float64)
        self.history_index = 0
        self.is_initialized = False
        
        self.kalman_state = None
        self.kalman_covariance = None
        
    def reset(self):
        self.position_history = np.zeros((self.history_size, 2), dtype=np.float64)
        self.velocity_history = np.zeros((self.history_size, 2), dtype=np.float64)
        self.history_index = 0
        self.is_initialized = False
        self.kalman_state = None
        self.kalman_covariance = None
        
    def update(self, x: float, y: float) -> Tuple[np.ndarray, np.ndarray]:
        new_position = np.array([x, y], dtype=np.float64)
        
        if not self.is_initialized:
            self.position_history[:] = new_position
            self.velocity_history[:] = 0
            self.is_initialized = True
            self.kalman_state = new_position.copy()
            self.kalman_covariance = np.eye(2) * 100.0
        else:
            prev_position = self.position_history[(self.history_index - 1) % self.history_size]
            new_velocity = (new_position - prev_position) * self.sample_rate
            
            self.position_history[self.history_index] = new_position
            self.velocity_history[self.history_index] = new_velocity
        
        self.history_index = (self.history_index + 1) % self.history_size
        
        return new_position, self.velocity_history[(self.history_index - 1) % self.history_size]
    
    def moving_average_filter(self, window_size: int = 5) -> np.ndarray:
        if not self.is_initialized or window_size > self.history_size:
            return self.position_history[self.history_index - 1] if self.is_initialized else np.zeros(2)
        
        window_size = min(window_size, self.history_size)
        indices = (np.arange(self.history_index - window_size, self.history_index) + self.history_size) % self.history_size
        
        positions = self.position_history[indices]
        weights = np.linspace(0.5, 1.0, window_size)
        weights = weights / weights.sum()
        
        filtered_position = np.average(positions, axis=0, weights=weights)
        
        return filtered_position
    
    def exponential_smoothing(self, alpha: float = 0.3) -> np.ndarray:
        if not self.is_initialized:
            return np.zeros(2)
        
        positions = self.position_history
        
        smoothed = positions[0].copy()
        for i in range(1, self.history_size):
            smoothed = alpha * positions[i] + (1 - alpha) * smoothed
        
        return smoothed
    
    def kalman_filter(self, measurement_noise: float = 5.0, process_noise: float = 1.0) -> np.ndarray:
        if self.kalman_state is None:
            return np.zeros(2)
        
        F = np.eye(2)
        Q = np.eye(2) * process_noise
        H = np.eye(2)
        R = np.eye(2) * measurement_noise
        
        x_pred = F @ self.kalman_state
        P_pred = F @ self.kalman_covariance @ F.T + Q
        
        current_pos = self.position_history[(self.history_index - 1) % self.history_size]
        y = current_pos - H @ x_pred
        
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        
        self.kalman_state = x_pred + K @ y
        self.kalman_covariance = (np.eye(2) - K @ H) @ P_pred
        
        return self.kalman_state.copy()
    
    def get_velocity_stats(self) -> Dict[str, float]:
        if not self.is_initialized:
            return {'mean': 0.0, 'std': 0.0, 'max': 0.0, 'min': 0.0}
        
        velocities = np.linalg.norm(self.velocity_history, axis=1)
        
        return {
            'mean': float(np.mean(velocities)),
            'std': float(np.std(velocities)),
            'max': float(np.max(velocities)),
            'min': float(np.min(velocities))
        }
    
    def get_acceleration(self) -> np.ndarray:
        if not self.is_initialized or self.history_size < 3:
            return np.zeros(2)
        
        velocities = self.velocity_history
        dt = 1.0 / self.sample_rate
        
        acceleration = np.gradient(velocities, dt, axis=0)
        
        return acceleration[(self.history_index - 1) % self.history_size]
    
    def detect_impulse(self, threshold: float = 50.0) -> Tuple[bool, float, str]:
        if not self.is_initialized:
            return False, 0.0, 'none'
        
        recent_velocities = self.velocity_history[
            max(0, self.history_index - 5):self.history_index
        ]
        
        if len(recent_velocities) < 2:
            return False, 0.0, 'none'
        
        y_velocities = recent_velocities[:, 1]
        
        max_velocity = np.max(np.abs(y_velocities))
        direction = 'up' if y_velocities[-1] < -threshold else 'down' if y_velocities[-1] > threshold else 'none'
        
        is_impulse = max_velocity > threshold
        
        return is_impulse, max_velocity, direction


class VectorizedGuitarMapper:
    def __init__(self, string_count: int = 6, fret_count: int = 13):
        self.string_count = string_count
        self.fret_count = fret_count
        
        self.open_notes = np.array([82.41, 110.00, 146.83, 196.00, 246.94, 329.63], dtype=np.float64)
        self.string_names = ['E2', 'A2', 'D3', 'G3', 'B3', 'E4']
        self.note_names = np.array(['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'])
        
        self._precompute_frequency_table()
        
    def _precompute_frequency_table(self):
        self.frequency_table = np.zeros((self.string_count, self.fret_count), dtype=np.float64)
        
        for string_idx in range(self.string_count):
            frets = np.arange(self.fret_count)
            self.frequency_table[string_idx] = self.open_notes[string_idx] * (2 ** (frets / 12))
    
    def calculate_string_positions_vectorized(
        self, 
        neck_y_start: float, 
        neck_y_end: float
    ) -> np.ndarray:
        neck_height = neck_y_end - neck_y_start
        string_spacing = neck_height / (self.string_count + 1)
        
        positions = neck_y_start + string_spacing * np.arange(1, self.string_count + 1)
        
        return positions.astype(np.int32)
    
    def find_nearest_string_vectorized(
        self, 
        y_position: float, 
        string_positions: np.ndarray, 
        threshold: float = 40.0
    ) -> Tuple[int, float]:
        distances = np.abs(string_positions - y_position)
        
        min_idx = np.argmin(distances)
        min_distance = distances[min_idx]
        
        if min_distance < threshold:
            return int(min_idx), float(min_distance)
        else:
            return -1, float('inf')
    
    def find_nearest_string_batch(
        self,
        y_positions: np.ndarray,
        string_positions: np.ndarray,
        threshold: float = 40.0
    ) -> np.ndarray:
        y_positions = np.asarray(y_positions).reshape(-1, 1)
        string_positions = np.asarray(string_positions).reshape(1, -1)
        
        distances = np.abs(y_positions - string_positions)
        
        min_indices = np.argmin(distances, axis=1)
        min_distances = np.min(distances, axis=1)
        
        result = np.where(min_distances < threshold, min_indices, -1)
        
        return result.astype(np.int32)
    
    def get_frequency_vectorized(self, string_idx: int, fret: int) -> float:
        if 0 <= string_idx < self.string_count and 0 <= fret < self.fret_count:
            return float(self.frequency_table[string_idx, fret])
        return 0.0
    
    def get_frequencies_batch(self, string_indices: np.ndarray, frets: np.ndarray) -> np.ndarray:
        string_indices = np.asarray(string_indices, dtype=np.int32)
        frets = np.asarray(frets, dtype=np.int32)
        
        valid_mask = (string_indices >= 0) & (string_indices < self.string_count) & \
                     (frets >= 0) & (frets < self.fret_count)
        
        result = np.zeros_like(string_indices, dtype=np.float64)
        
        valid_strings = string_indices[valid_mask]
        valid_frets = frets[valid_mask]
        
        result[valid_mask] = self.frequency_table[valid_strings, valid_frets]
        
        return result
    
    def calculate_fret_vectorized(
        self, 
        x_position: float, 
        neck_x_start: float, 
        neck_width: float
    ) -> int:
        relative_x = x_position - neck_x_start
        
        if relative_x < 0:
            return 0
        
        fret_width = neck_width / (self.fret_count - 1)
        fret = int(np.floor(relative_x / fret_width))
        
        return min(fret, self.fret_count - 1)
    
    def get_note_name_vectorized(self, frequency: float, string_idx: int = 0) -> str:
        if string_idx < 0 or string_idx >= self.string_count or frequency <= 0:
            return "Unknown"
        
        base_freq = self.open_notes[string_idx]
        
        semitones = np.round(12 * np.log2(frequency / base_freq))
        
        base_note_idx = np.array([4, 9, 2, 7, 11, 4])[string_idx]
        
        note_idx = int((base_note_idx + semitones) % 12)
        octave = int(2 + (base_note_idx + semitones) // 12)
        
        return f"{self.note_names[note_idx]}{octave}"
    
    def calculate_harmonic_content_vectorized(
        self, 
        frequency: float, 
        sample_rate: float = 44100,
        duration: float = 1.0,
        harmonic_count: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, duration, num_samples, endpoint=False)
        
        harmonics = np.arange(1, harmonic_count + 1)
        harmonic_frequencies = harmonics * frequency
        
        valid_mask = harmonic_frequencies < sample_rate / 2
        valid_harmonics = harmonic_frequencies[valid_mask]
        
        wave = np.zeros(num_samples, dtype=np.float64)
        
        for i, freq in enumerate(valid_harmonics):
            amplitude = 1.0 / (i + 1) * (0.7 ** i)
            wave += amplitude * np.sin(2 * np.pi * freq * t)
        
        return wave, valid_harmonics


class ExpressionAnalyzer:
    def __init__(self):
        self.velocity_min = 0.0
        self.velocity_max = 200.0
        self.brightness_min = 0.3
        self.brightness_max = 1.0
        
        self.expression_history = []
        self.max_history = 100
        
    def velocity_to_volume(self, velocity: float) -> float:
        normalized_velocity = np.clip(
            (velocity - self.velocity_min) / (self.velocity_max - self.velocity_min),
            0.0, 1.0
        )
        
        volume = 0.2 + 0.8 * (normalized_velocity ** 0.7)
        
        return float(np.clip(volume, 0.0, 1.0))
    
    def velocity_to_brightness(self, velocity: float) -> float:
        normalized_velocity = np.clip(
            (velocity - self.velocity_min) / (self.velocity_max - self.velocity_min),
            0.0, 1.0
        )
        
        brightness = self.brightness_min + (self.brightness_max - self.brightness_min) * normalized_velocity
        
        return float(brightness)
    
    def velocity_to_harmonic_decay(self, velocity: float) -> float:
        normalized_velocity = np.clip(
            (velocity - self.velocity_min) / (self.velocity_max - self.velocity_min),
            0.0, 1.0
        )
        
        decay = 0.5 + 0.45 * normalized_velocity
        
        return float(decay)
    
    def velocity_to_attack_time(self, velocity: float) -> float:
        normalized_velocity = np.clip(
            (velocity - self.velocity_min) / (self.velocity_max - self.velocity_min),
            0.0, 1.0
        )
        
        attack = 0.03 - 0.02 * normalized_velocity
        
        return float(max(0.005, attack))
    
    def analyze_expression_batch(
        self,
        velocities: np.ndarray
    ) -> Dict[str, np.ndarray]:
        velocities = np.asarray(velocities, dtype=np.float64)
        
        normalized = np.clip(
            (velocities - self.velocity_min) / (self.velocity_max - self.velocity_min),
            0.0, 1.0
        )
        
        volumes = 0.2 + 0.8 * (normalized ** 0.7)
        volumes = np.clip(volumes, 0.0, 1.0)
        
        brightness = self.brightness_min + (self.brightness_max - self.brightness_min) * normalized
        
        harmonic_decay = 0.5 + 0.45 * normalized
        
        attack_times = 0.03 - 0.02 * normalized
        attack_times = np.maximum(0.005, attack_times)
        
        return {
            'volume': volumes,
            'brightness': brightness,
            'harmonic_decay': harmonic_decay,
            'attack_time': attack_times,
            'normalized_velocity': normalized
        }
    
    def update_expression_history(self, velocity: float, timestamp: float):
        self.expression_history.append({
            'velocity': velocity,
            'timestamp': timestamp
        })
        
        if len(self.expression_history) > self.max_history:
            self.expression_history = self.expression_history[-self.max_history:]
    
    def get_recent_expression_stats(self, window_seconds: float = 5.0) -> Dict[str, float]:
        if not self.expression_history:
            return {'mean': 0.5, 'std': 0.0, 'min': 0.0, 'max': 1.0, 'count': 0}
        
        latest_time = self.expression_history[-1]['timestamp']
        cutoff_time = latest_time - window_seconds * 1000
        
        recent_velocities = [
            entry['velocity'] 
            for entry in self.expression_history 
            if entry['timestamp'] >= cutoff_time
        ]
        
        if not recent_velocities:
            recent_velocities = [entry['velocity'] for entry in self.expression_history]
        
        velocities = np.array(recent_velocities)
        
        return {
            'mean': float(np.mean(velocities)),
            'std': float(np.std(velocities)),
            'min': float(np.min(velocities)),
            'max': float(np.max(velocities)),
            'count': len(recent_velocities)
        }
