import cv2
import numpy as np
from collections import deque


class AirGuitar:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        
        self.guitar_neck_x = int(width * 0.35)
        self.guitar_neck_y_start = int(height * 0.2)
        self.guitar_neck_y_end = int(height * 0.8)
        self.guitar_neck_width = 20
        
        self.strum_zone_x_start = self.guitar_neck_x + 100
        self.strum_zone_x_end = int(width * 0.85)
        self.strum_zone_y = int(height * 0.5)
        self.strum_zone_height = 100
        
        self.string_count = 6
        self.string_positions = self._calculate_string_positions()
        
        self.guitar_notes = self._initialize_guitar_notes()
        
        self.right_hand_history = deque(maxlen=10)
        self.right_hand_velocity = []
        self.last_strum_time = 0
        self.strum_cooldown = 150
        
        self.current_pitch = 0
        self.current_string = 0
        self.is_strumming = False
        self.last_note = None
        
    def _calculate_string_positions(self):
        neck_height = self.guitar_neck_y_end - self.guitar_neck_y_start
        string_spacing = neck_height / (self.string_count + 1)
        
        positions = []
        for i in range(self.string_count):
            y_pos = self.guitar_neck_y_start + int(string_spacing * (i + 1))
            positions.append(y_pos)
        return positions
    
    def _initialize_guitar_notes(self):
        open_notes = [82.41, 110.00, 146.83, 196.00, 246.94, 329.63]
        
        notes = {}
        for string_idx in range(self.string_count):
            notes[string_idx] = {}
            base_freq = open_notes[string_idx]
            
            for fret in range(13):
                freq = base_freq * (2 ** (fret / 12))
                notes[string_idx][fret] = freq
        
        return notes
    
    def draw_guitar_visual(self, img):
        neck_color = (139, 69, 19)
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
        
        string_colors = [
            (255, 255, 255),
            (200, 200, 200),
            (180, 180, 180),
            (255, 200, 150),
            (200, 150, 100),
            (150, 100, 50)
        ]
        
        for idx, y_pos in enumerate(self.string_positions):
            cv2.line(
                img,
                (self.guitar_neck_x - 20, y_pos),
                (self.strum_zone_x_end + 20, y_pos),
                string_colors[idx],
                2
            )
        
        cv2.rectangle(
            img,
            (self.strum_zone_x_start, self.strum_zone_y - self.strum_zone_height // 2),
            (self.strum_zone_x_end, self.strum_zone_y + self.strum_zone_height // 2),
            (0, 255, 0),
            2
        )
        
        cv2.putText(
            img,
            "Strum Zone",
            (self.strum_zone_x_start, self.strum_zone_y - self.strum_zone_height // 2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )
        
        return img
    
    def calculate_pitch(self, left_hand_landmarks):
        if not left_hand_landmarks or len(left_hand_landmarks) < 9:
            return 0, None
        
        index_finger = left_hand_landmarks[8]
        index_x = index_finger[1]
        index_y = index_finger[2]
        
        if index_x < self.guitar_neck_x - 50 or index_x > self.guitar_neck_x + self.guitar_neck_width + 50:
            return 0, None
        
        nearest_string = None
        min_distance = float('inf')
        
        for idx, string_y in enumerate(self.string_positions):
            distance = abs(index_y - string_y)
            if distance < min_distance and distance < 40:
                min_distance = distance
                nearest_string = idx
        
        if nearest_string is None:
            return 0, None
        
        relative_x = index_x - self.guitar_neck_x
        fret_width = self.guitar_neck_width / 12
        
        if relative_x < 0:
            fret = 0
        else:
            fret = min(int(relative_x / fret_width), 12)
        
        self.current_string = nearest_string
        self.current_pitch = self.guitar_notes[nearest_string][fret]
        
        return self.current_pitch, {
            'string': nearest_string,
            'fret': fret,
            'frequency': self.current_pitch
        }
    
    def detect_strum(self, right_hand_landmarks, current_time):
        if not right_hand_landmarks or len(right_hand_landmarks) < 5:
            return False, 0
        
        index_finger = right_hand_landmarks[8]
        middle_finger = right_hand_landmarks[12]
        
        hand_x = (index_finger[1] + middle_finger[1]) / 2
        hand_y = (index_finger[2] + middle_finger[2]) / 2
        
        in_strum_zone = (
            self.strum_zone_x_start <= hand_x <= self.strum_zone_x_end and
            self.strum_zone_y - self.strum_zone_height // 2 <= hand_y <= self.strum_zone_y + self.strum_zone_height // 2
        )
        
        if not in_strum_zone:
            self.right_hand_history.clear()
            self.is_strumming = False
            return False, 0
        
        self.right_hand_history.append(hand_y)
        
        if len(self.right_hand_history) < 5:
            return False, 0
        
        recent_y = list(self.right_hand_history)[-5:]
        velocity = recent_y[-1] - recent_y[0]
        
        strum_threshold = 20
        is_strumming = abs(velocity) > strum_threshold
        
        if is_strumming and (current_time - self.last_strum_time) > self.strum_cooldown:
            self.last_strum_time = current_time
            self.is_strumming = True
            
            velocity_magnitude = abs(velocity)
            velocity_normalized = min(velocity_magnitude / 100.0, 1.0)
            
            return True, velocity_normalized
        
        return False, 0
    
    def get_active_string(self, right_hand_landmarks):
        if not right_hand_landmarks or len(right_hand_landmarks) < 9:
            return None
        
        index_finger = right_hand_landmarks[8]
        hand_y = index_finger[2]
        
        nearest_string = None
        min_distance = float('inf')
        
        for idx, string_y in enumerate(self.string_positions):
            distance = abs(hand_y - string_y)
            if distance < min_distance and distance < 50:
                min_distance = distance
                nearest_string = idx
        
        return nearest_string
    
    def draw_hand_feedback(self, img, left_info, right_info, note_info=None):
        if left_info and len(left_info) >= 9:
            index_x, index_y = left_info[8][1], left_info[8][2]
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
            
            color = (255, 0, 0) if in_zone else (100, 100, 100)
            cv2.circle(img, (index_x, index_y), 15, color, -1)
            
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
            info_text = f"String: {note_info['string'] + 1} | Fret: {note_info['fret']} | Freq: {note_info['frequency']:.1f}Hz"
            cv2.putText(
                img,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
        
        return img
