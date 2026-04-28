import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any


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
    
    def get_frequency_vectorized(self, string_idx: int, fret: int) -> float:
        if 0 <= string_idx < self.string_count and 0 <= fret < self.fret_count:
            return float(self.frequency_table[string_idx, fret])
        return 0.0
    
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


class ExpressionMapping:
    VELOCITY_MIN = 0.0
    VELOCITY_MAX = 200.0
    BRIGHTNESS_MIN = 0.3
    BRIGHTNESS_MAX = 1.0
    
    @staticmethod
    def velocity_to_volume(velocity: float) -> float:
        normalized_velocity = np.clip(
            (velocity - ExpressionMapping.VELOCITY_MIN) / 
            (ExpressionMapping.VELOCITY_MAX - ExpressionMapping.VELOCITY_MIN),
            0.0, 1.0
        )
        
        volume = 0.2 + 0.8 * (normalized_velocity ** 0.7)
        
        return float(np.clip(volume, 0.0, 1.0))
    
    @staticmethod
    def velocity_to_brightness(velocity: float) -> float:
        normalized_velocity = np.clip(
            (velocity - ExpressionMapping.VELOCITY_MIN) / 
            (ExpressionMapping.VELOCITY_MAX - ExpressionMapping.VELOCITY_MIN),
            0.0, 1.0
        )
        
        brightness = ExpressionMapping.BRIGHTNESS_MIN + \
            (ExpressionMapping.BRIGHTNESS_MAX - ExpressionMapping.BRIGHTNESS_MIN) * normalized_velocity
        
        return float(brightness)
    
    @staticmethod
    def velocity_to_harmonic_decay(velocity: float) -> float:
        normalized_velocity = np.clip(
            (velocity - ExpressionMapping.VELOCITY_MIN) / 
            (ExpressionMapping.VELOCITY_MAX - ExpressionMapping.VELOCITY_MIN),
            0.0, 1.0
        )
        
        decay = 0.5 + 0.45 * normalized_velocity
        
        return float(decay)
    
    @staticmethod
    def velocity_to_attack_time(velocity: float) -> float:
        normalized_velocity = np.clip(
            (velocity - ExpressionMapping.VELOCITY_MIN) / 
            (ExpressionMapping.VELOCITY_MAX - ExpressionMapping.VELOCITY_MIN),
            0.0, 1.0
        )
        
        attack = 0.03 - 0.02 * normalized_velocity
        
        return float(max(0.005, attack))
    
    @staticmethod
    def analyze_expression(velocity: float) -> Dict[str, float]:
        normalized_velocity = np.clip(
            (velocity - ExpressionMapping.VELOCITY_MIN) / 
            (ExpressionMapping.VELOCITY_MAX - ExpressionMapping.VELOCITY_MIN),
            0.0, 1.0
        )
        
        volume = 0.2 + 0.8 * (normalized_velocity ** 0.7)
        volume = float(np.clip(volume, 0.0, 1.0))
        
        brightness = ExpressionMapping.BRIGHTNESS_MIN + \
            (ExpressionMapping.BRIGHTNESS_MAX - ExpressionMapping.BRIGHTNESS_MIN) * normalized_velocity
        
        harmonic_decay = 0.5 + 0.45 * normalized_velocity
        
        attack_time = 0.03 - 0.02 * normalized_velocity
        attack_time = float(max(0.005, attack_time))
        
        return {
            'volume': volume,
            'brightness': float(brightness),
            'harmonic_decay': float(harmonic_decay),
            'attack_time': attack_time,
            'normalized_velocity': float(normalized_velocity)
        }


class AirGuitar:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        
        self.guitar_neck_x = int(width * 0.25)
        self.guitar_neck_y_start = int(height * 0.15)
        self.guitar_neck_y_end = int(height * 0.85)
        self.guitar_neck_width = int(width * 0.15)
        
        self.strum_zone_x_start = self.guitar_neck_x + self.guitar_neck_width + 50
        self.strum_zone_x_end = int(width * 0.9)
        self.strum_zone_y = int(height * 0.5)
        self.strum_zone_height = 180
        
        self.string_count = 6
        self.fret_count = 13
        
        self.guitar_mapper = VectorizedGuitarMapper(
            string_count=self.string_count,
            fret_count=self.fret_count
        )
        
        self.string_positions = self.guitar_mapper.calculate_string_positions_vectorized(
            self.guitar_neck_y_start,
            self.guitar_neck_y_end
        )
        
        self.right_hand_processor = VectorizedSignalProcessor(
            history_size=30,
            sample_rate=30.0
        )
        self.left_hand_processor = VectorizedSignalProcessor(
            history_size=30,
            sample_rate=30.0
        )
        
        self.last_strum_time = 0
        self.strum_cooldown = 120
        
        self.strum_velocity_threshold = 30.0
        
        self.current_pitch = 0
        self.current_string = 0
        self.current_fret = 0
        self.is_strumming = False
        self.last_note = None
        
        self.current_expression = {
            'velocity': 0.5,
            'volume': 0.5,
            'brightness': 0.5,
            'harmonic_decay': 0.7,
            'attack_time': 0.02
        }
        
        self.strum_direction = 'none'
        
    def reset(self):
        self.right_hand_processor.reset()
        self.left_hand_processor.reset()
        self.last_strum_time = 0
        self.is_strumming = False
        
    def draw_guitar_visual(self, img):
        neck_color = (101, 67, 33)
        cv2.rectangle(
            img,
            (self.guitar_neck_x, self.guitar_neck_y_start),
            (self.guitar_neck_x + self.guitar_neck_width, self.guitar_neck_y_end),
            neck_color,
            -1
        )
        
        fret_count = 12
        for fret in range(fret_count + 1):
            fret_x = self.guitar_neck_x + int(
                (self.guitar_neck_width / (fret_count + 1)) * (fret + 1)
            )
            cv2.line(
                img,
                (fret_x, self.guitar_neck_y_start),
                (fret_x, self.guitar_neck_y_end),
                (200, 200, 200),
                2
            )
            
            if fret in [3, 5, 7, 9, 12]:
                dot_y = int((self.guitar_neck_y_start + self.guitar_neck_y_end) / 2)
                dot_x = fret_x - int(self.guitar_neck_width / (fret_count + 1) / 2)
                if fret == 12:
                    cv2.circle(img, (dot_x, dot_y - 20), 6, (255, 255, 255), -1)
                    cv2.circle(img, (dot_x, dot_y + 20), 6, (255, 255, 255), -1)
                else:
                    cv2.circle(img, (dot_x, dot_y), 6, (255, 255, 255), -1)
        
        string_colors = [
            (255, 255, 255),
            (220, 220, 220),
            (190, 190, 190),
            (255, 215, 0),
            (218, 165, 32),
            (205, 133, 63)
        ]
        
        for idx, y_pos in enumerate(self.string_positions):
            thickness = 3 - idx // 3
            cv2.line(
                img,
                (self.guitar_neck_x - 30, y_pos),
                (self.strum_zone_x_end + 30, y_pos),
                string_colors[idx],
                max(1, thickness)
            )
        
        zone_color = (0, 255, 0) if self.current_expression['velocity'] > 0.5 else (0, 200, 255)
        
        cv2.rectangle(
            img,
            (self.strum_zone_x_start, self.strum_zone_y - self.strum_zone_height // 2),
            (self.strum_zone_x_end, self.strum_zone_y + self.strum_zone_height // 2),
            zone_color,
            2
        )
        
        cv2.putText(
            img,
            "Strum Zone",
            (self.strum_zone_x_start, self.strum_zone_y - self.strum_zone_height // 2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            zone_color,
            2
        )
        
        if self.is_strumming:
            arrow_color = (0, 0, 255)
            arrow_start_y = self.strum_zone_y
            arrow_end_y = self.strum_zone_y + (50 if self.strum_direction == 'down' else -50)
            
            cv2.arrowedLine(
                img,
                (self.strum_zone_x_start + 30, arrow_start_y),
                (self.strum_zone_x_start + 30, arrow_end_y),
                arrow_color,
                3
            )
        
        return img
    
    def calculate_pitch(self, left_hand_landmarks) -> Tuple[float, Optional[Dict[str, Any]]]:
        if not left_hand_landmarks or len(left_hand_landmarks) < 9:
            return 0, None
        
        index_finger = left_hand_landmarks[8]
        index_x = float(index_finger[1])
        index_y = float(index_finger[2])
        
        _, _ = self.left_hand_processor.update(index_x, index_y)
        
        filtered_position = self.left_hand_processor.kalman_filter(
            measurement_noise=8.0,
            process_noise=0.5
        )
        filtered_x, filtered_y = filtered_position
        
        neck_left = self.guitar_neck_x - 30
        neck_right = self.guitar_neck_x + self.guitar_neck_width + 30
        
        if filtered_x < neck_left or filtered_x > neck_right:
            return 0, None
        
        string_idx, distance = self.guitar_mapper.find_nearest_string_vectorized(
            filtered_y,
            self.string_positions,
            threshold=50.0
        )
        
        if string_idx < 0:
            return 0, None
        
        relative_x = filtered_x - self.guitar_neck_x
        fret = self.guitar_mapper.calculate_fret_vectorized(
            filtered_x,
            self.guitar_neck_x,
            self.guitar_neck_width
        )
        
        frequency = self.guitar_mapper.get_frequency_vectorized(string_idx, fret)
        
        self.current_string = string_idx
        self.current_fret = fret
        self.current_pitch = frequency
        
        note_name = self.guitar_mapper.get_note_name_vectorized(frequency, string_idx)
        
        return frequency, {
            'string': string_idx,
            'fret': fret,
            'frequency': frequency,
            'note_name': note_name,
            'distance_to_string': distance,
            'filtered_position': (filtered_x, filtered_y)
        }
    
    def detect_strum(self, right_hand_landmarks, current_time: float) -> Tuple[bool, float, Dict[str, Any]]:
        if not right_hand_landmarks or len(right_hand_landmarks) < 5:
            self.strum_direction = 'none'
            return False, 0.0, {}
        
        index_finger = right_hand_landmarks[8]
        middle_finger = right_hand_landmarks[12]
        
        hand_x = (float(index_finger[1]) + float(middle_finger[1])) / 2.0
        hand_y = (float(index_finger[2]) + float(middle_finger[2])) / 2.0
        
        in_strum_zone = (
            self.strum_zone_x_start <= hand_x <= self.strum_zone_x_end and
            self.strum_zone_y - self.strum_zone_height // 2 <= hand_y <= self.strum_zone_y + self.strum_zone_height // 2
        )
        
        if not in_strum_zone:
            self.right_hand_processor.reset()
            self.is_strumming = False
            self.strum_direction = 'none'
            return False, 0.0, {}
        
        position, velocity = self.right_hand_processor.update(hand_x, hand_y)
        
        velocity_stats = self.right_hand_processor.get_velocity_stats()
        
        is_impulse, max_velocity, direction = self.right_hand_processor.detect_impulse(
            threshold=self.strum_velocity_threshold
        )
        
        if is_impulse and max_velocity > self.strum_velocity_threshold:
            if (current_time - self.last_strum_time) > self.strum_cooldown:
                self.last_strum_time = current_time
                self.is_strumming = True
                self.strum_direction = direction
                
                normalized_velocity = min(max_velocity / 200.0, 1.0)
                
                expression = ExpressionMapping.analyze_expression(max_velocity)
                
                self.current_expression = {
                    'velocity': float(expression['normalized_velocity']),
                    'volume': float(expression['volume']),
                    'brightness': float(expression['brightness']),
                    'harmonic_decay': float(expression['harmonic_decay']),
                    'attack_time': float(expression['attack_time']),
                    'direction': direction,
                    'raw_velocity': max_velocity
                }
                
                return True, normalized_velocity, self.current_expression
        
        if not is_impulse:
            self.is_strumming = False
        
        return False, 0.0, {}
    
    def get_expression_stats(self) -> Dict[str, Any]:
        return {
            'current': self.current_expression,
            'recent_average': {'mean': 0.5, 'std': 0.0, 'min': 0.0, 'max': 1.0, 'count': 0}
        }
    
    def get_active_string(self, right_hand_landmarks) -> Optional[int]:
        if not right_hand_landmarks or len(right_hand_landmarks) < 9:
            return None
        
        index_finger = right_hand_landmarks[8]
        hand_y = float(index_finger[2])
        
        string_idx, _ = self.guitar_mapper.find_nearest_string_vectorized(
            hand_y,
            self.string_positions,
            threshold=60.0
        )
        
        return string_idx if string_idx >= 0 else None
    
    def draw_hand_feedback(self, img, left_info, right_info, note_info=None, expression_info=None):
        if left_info and len(left_info) >= 9:
            index_x, index_y = left_info[8][1], left_info[8][2]
            
            filtered_pos = self.left_hand_processor.kalman_filter()
            if np.sum(np.abs(filtered_pos)) > 0:
                filter_x, filter_y = int(filtered_pos[0]), int(filtered_pos[1])
                cv2.circle(img, (filter_x, filter_y), 8, (0, 0, 255), 1)
            
            cv2.circle(img, (index_x, index_y), 15, (0, 255, 0), -1)
            cv2.putText(
                img,
                "Press",
                (index_x - 30, index_y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
        
        if right_info and len(right_info) >= 9:
            index_x, index_y = right_info[8][1], right_info[8][2]
            
            in_zone = (
                self.strum_zone_x_start <= index_x <= self.strum_zone_x_end and
                self.strum_zone_y - self.strum_zone_height // 2 <= index_y <= self.strum_zone_y + self.strum_zone_height // 2
            )
            
            velocity_color = (0, 0, 255) if self.is_strumming else (100, 100, 100)
            base_color = (255, 0, 0) if in_zone else (100, 100, 100)
            
            cv2.circle(img, (index_x, index_y), 15, base_color, -1)
            
            if self.is_strumming:
                cv2.circle(img, (index_x, index_y), 20, velocity_color, 2)
            
            if in_zone:
                cv2.putText(
                    img,
                    "Strum",
                    (index_x - 30, index_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    2
                )
        
        if note_info:
            info_text = (
                f"String: {note_info['string'] + 1} | "
                f"Fret: {note_info['fret']} | "
                f"Note: {note_info.get('note_name', 'N/A')} | "
                f"Freq: {note_info['frequency']:.1f}Hz"
            )
            cv2.putText(
                img,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        if expression_info and expression_info.get('velocity', 0) > 0:
            expr = expression_info
            velocity_bar_width = int(expr['velocity'] * 100)
            
            cv2.rectangle(img, (10, 50), (120, 70), (50, 50, 50), -1)
            cv2.rectangle(img, (10, 50), (10 + velocity_bar_width, 70), (0, 255, 0), -1)
            cv2.putText(img, "Velocity", (125, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            brightness_bar_width = int(expr['brightness'] * 100)
            cv2.rectangle(img, (10, 80), (120, 100), (50, 50, 50), -1)
            cv2.rectangle(img, (10, 80), (10 + brightness_bar_width, 100), (255, 200, 0), -1)
            cv2.putText(img, "Brightness", (125, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            direction_text = f"Direction: {expr.get('direction', 'none')}"
            cv2.putText(
                img,
                direction_text,
                (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )
        
        return img
