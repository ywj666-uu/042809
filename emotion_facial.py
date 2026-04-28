import cv2
import numpy as np
from typing import Dict, Tuple, Optional, List, Any
import mediapipe as mp
from dataclasses import dataclass
from collections import deque


@dataclass
class EmotionState:
    emotion: str
    confidence: float
    distortion: float
    reverb: float
    brightness: float
    timestamp: float


class FacialEmotionDetector:
    def __init__(self, max_num_faces: int = 1, min_detection_confidence: float = 0.5):
        self.max_num_faces = max_num_faces
        self.min_detection_confidence = min_detection_confidence
        
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        self.emotion_history = deque(maxlen=30)
        self.current_emotion = "neutral"
        self.emotion_confidence = 0.0
        
        self.landmark_history = deque(maxlen=10)
        
        self.is_enabled = True
        self.is_face_detected = False
        
        self.emotion_effect_mapping = {
            'happy': {
                'distortion': 0.3,
                'reverb': 0.4,
                'brightness': 0.8,
                'color': (0, 255, 100)
            },
            'sad': {
                'distortion': 0.0,
                'reverb': 0.7,
                'brightness': 0.3,
                'color': (100, 100, 255)
            },
            'angry': {
                'distortion': 0.6,
                'reverb': 0.2,
                'brightness': 0.9,
                'color': (0, 0, 255)
            },
            'surprised': {
                'distortion': 0.4,
                'reverb': 0.5,
                'brightness': 0.7,
                'color': (255, 255, 0)
            },
            'fearful': {
                'distortion': 0.2,
                'reverb': 0.8,
                'brightness': 0.4,
                'color': (150, 0, 150)
            },
            'disgusted': {
                'distortion': 0.5,
                'reverb': 0.3,
                'brightness': 0.6,
                'color': (0, 150, 0)
            },
            'neutral': {
                'distortion': 0.1,
                'reverb': 0.3,
                'brightness': 0.5,
                'color': (200, 200, 200)
            }
        }
        
        self.LEFT_EYE_TOP = 386
        self.LEFT_EYE_BOTTOM = 374
        self.RIGHT_EYE_TOP = 385
        self.RIGHT_EYE_BOTTOM = 373
        
        self.LEFT_EYEBROW_INNER = 55
        self.LEFT_EYEBROW_OUTER = 285
        self.RIGHT_EYEBROW_INNER = 285
        self.RIGHT_EYEBROW_OUTER = 276
        
        self.MOUTH_LEFT = 61
        self.MOUTH_RIGHT = 291
        self.MOUTH_TOP = 13
        self.MOUTH_BOTTOM = 14
        
        self.NOSE_TIP = 1
        
        self.JAW_LEFT = 234
        self.JAW_RIGHT = 454
        
    def process_frame(self, img: np.ndarray) -> Tuple[np.ndarray, Optional[EmotionState]]:
        if not self.is_enabled:
            return img, None
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(img_rgb)
        
        emotion_state = None
        
        if results.multi_face_landmarks:
            self.is_face_detected = True
            
            for face_landmarks in results.multi_face_landmarks:
                landmarks = self._extract_landmarks(img, face_landmarks)
                self.landmark_history.append(landmarks)
                
                emotion = self._detect_emotion_from_landmarks(landmarks)
                self.emotion_history.append(emotion)
                
                smoothed_emotion = self._smooth_emotion()
                self.current_emotion = smoothed_emotion
                self.emotion_confidence = 0.7
                
                emotion_state = self._create_emotion_state(smoothed_emotion)
                
                self._draw_face_overlay(img, face_landmarks, emotion_state)
        else:
            self.is_face_detected = False
        
        return img, emotion_state
    
    def _extract_landmarks(
        self, 
        img: np.ndarray, 
        landmarks
    ) -> Dict[str, Tuple[float, float]]:
        h, w, _ = img.shape
        
        landmark_data = {}
        
        landmark_data['left_eye_top'] = (
            landmarks.landmark[self.LEFT_EYE_TOP].x * w,
            landmarks.landmark[self.LEFT_EYE_TOP].y * h
        )
        landmark_data['left_eye_bottom'] = (
            landmarks.landmark[self.LEFT_EYE_BOTTOM].x * w,
            landmarks.landmark[self.LEFT_EYE_BOTTOM].y * h
        )
        landmark_data['right_eye_top'] = (
            landmarks.landmark[self.RIGHT_EYE_TOP].x * w,
            landmarks.landmark[self.RIGHT_EYE_TOP].y * h
        )
        landmark_data['right_eye_bottom'] = (
            landmarks.landmark[self.RIGHT_EYE_BOTTOM].x * w,
            landmarks.landmark[self.RIGHT_EYE_BOTTOM].y * h
        )
        
        landmark_data['left_eyebrow_inner'] = (
            landmarks.landmark[self.LEFT_EYEBROW_INNER].x * w,
            landmarks.landmark[self.LEFT_EYEBROW_INNER].y * h
        )
        landmark_data['left_eyebrow_outer'] = (
            landmarks.landmark[self.LEFT_EYEBROW_OUTER].x * w,
            landmarks.landmark[self.LEFT_EYEBROW_OUTER].y * h
        )
        landmark_data['right_eyebrow_inner'] = (
            landmarks.landmark[self.RIGHT_EYEBROW_INNER].x * w,
            landmarks.landmark[self.RIGHT_EYEBROW_INNER].y * h
        )
        landmark_data['right_eyebrow_outer'] = (
            landmarks.landmark[self.RIGHT_EYEBROW_OUTER].x * w,
            landmarks.landmark[self.RIGHT_EYEBROW_OUTER].y * h
        )
        
        landmark_data['mouth_left'] = (
            landmarks.landmark[self.MOUTH_LEFT].x * w,
            landmarks.landmark[self.MOUTH_LEFT].y * h
        )
        landmark_data['mouth_right'] = (
            landmarks.landmark[self.MOUTH_RIGHT].x * w,
            landmarks.landmark[self.MOUTH_RIGHT].y * h
        )
        landmark_data['mouth_top'] = (
            landmarks.landmark[self.MOUTH_TOP].x * w,
            landmarks.landmark[self.MOUTH_TOP].y * h
        )
        landmark_data['mouth_bottom'] = (
            landmarks.landmark[self.MOUTH_BOTTOM].x * w,
            landmarks.landmark[self.MOUTH_BOTTOM].y * h
        )
        
        landmark_data['nose_tip'] = (
            landmarks.landmark[self.NOSE_TIP].x * w,
            landmarks.landmark[self.NOSE_TIP].y * h
        )
        
        return landmark_data
    
    def _detect_emotion_from_landmarks(self, landmarks: Dict[str, Tuple[float, float]]) -> str:
        mouth_width = np.linalg.norm(
            np.array(landmarks['mouth_right']) - np.array(landmarks['mouth_left'])
        )
        mouth_height = np.linalg.norm(
            np.array(landmarks['mouth_bottom']) - np.array(landmarks['mouth_top'])
        )
        
        left_eye_open = np.linalg.norm(
            np.array(landmarks['left_eye_bottom']) - np.array(landmarks['left_eye_top'])
        )
        right_eye_open = np.linalg.norm(
            np.array(landmarks['right_eye_bottom']) - np.array(landmarks['right_eye_top'])
        )
        avg_eye_open = (left_eye_open + right_eye_open) / 2
        
        left_eyebrow_y = landmarks['left_eyebrow_inner'][1]
        right_eyebrow_y = landmarks['right_eyebrow_inner'][1]
        avg_eyebrow_y = (left_eyebrow_y + right_eyebrow_y) / 2
        
        smile_ratio = mouth_height / max(mouth_width, 1)
        mouth_aspect_ratio = mouth_height / max(mouth_width, 1)
        
        eyebrow_height_ratio = avg_eyebrow_y / 480
        
        emotion_scores = {
            'happy': 0.0,
            'sad': 0.0,
            'angry': 0.0,
            'surprised': 0.0,
            'fearful': 0.0,
            'disgusted': 0.0,
            'neutral': 0.0
        }
        
        if smile_ratio > 0.25 and mouth_width > 60:
            emotion_scores['happy'] += 0.8
            if avg_eyebrow_y < 200:
                emotion_scores['happy'] += 0.2
        elif smile_ratio < 0.15:
            emotion_scores['sad'] += 0.6
            if avg_eyebrow_y > 250:
                emotion_scores['sad'] += 0.3
        
        if avg_eye_open > 25:
            emotion_scores['surprised'] += 0.7
            if mouth_height > 20:
                emotion_scores['surprised'] += 0.3
        
        if avg_eyebrow_y < 180 and avg_eye_open > 20:
            emotion_scores['angry'] += 0.5
            if mouth_width < 50:
                emotion_scores['angry'] += 0.3
        
        if avg_eye_open > 22 and avg_eyebrow_y < 190:
            emotion_scores['fearful'] += 0.5
            if mouth_height > 15:
                emotion_scores['fearful'] += 0.2
        
        max_emotion = max(emotion_scores, key=emotion_scores.get)
        max_score = emotion_scores[max_emotion]
        
        if max_score < 0.4:
            return 'neutral'
        
        return max_emotion
    
    def _smooth_emotion(self) -> str:
        if len(self.emotion_history) < 5:
            return 'neutral'
        
        emotion_counts = {}
        for emotion in list(self.emotion_history)[-10:]:
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        if not emotion_counts:
            return 'neutral'
        
        return max(emotion_counts, key=emotion_counts.get)
    
    def _create_emotion_state(self, emotion: str) -> EmotionState:
        mapping = self.emotion_effect_mapping.get(emotion, self.emotion_effect_mapping['neutral'])
        
        return EmotionState(
            emotion=emotion,
            confidence=self.emotion_confidence,
            distortion=mapping['distortion'],
            reverb=mapping['reverb'],
            brightness=mapping['brightness'],
            timestamp=cv2.getTickCount()
        )
    
    def _draw_face_overlay(
        self, 
        img: np.ndarray, 
        landmarks, 
        emotion_state: Optional[EmotionState]
    ) -> np.ndarray:
        h, w, _ = img.shape
        
        face_box = self._get_face_bounding_box(landmarks, w, h)
        if face_box:
            x1, y1, x2, y2 = face_box
            
            color = (200, 200, 200)
            if emotion_state:
                color = self.emotion_effect_mapping.get(
                    emotion_state.emotion, 
                    {'color': (200, 200, 200)}
                )['color']
            
            cv2.rectangle(
                img,
                (x1 - 10, y1 - 10),
                (x2 + 10, y2 + 10),
                color,
                2
            )
            
            if emotion_state:
                emotion_text = f"情绪: {emotion_state.emotion}"
                cv2.putText(
                    img,
                    emotion_text,
                    (x1 - 10, y1 - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )
                
                effect_text = f"失真:{emotion_state.distortion:.1f} 混响:{emotion_state.reverb:.1f}"
                cv2.putText(
                    img,
                    effect_text,
                    (x1 - 10, y2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
        
        return img
    
    def _get_face_bounding_box(self, landmarks, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
        x_coords = []
        y_coords = []
        
        for landmark in landmarks.landmark:
            x_coords.append(landmark.x * w)
            y_coords.append(landmark.y * h)
        
        if not x_coords or not y_coords:
            return None
        
        x_min = int(min(x_coords))
        x_max = int(max(x_coords))
        y_min = int(min(y_coords))
        y_max = int(max(y_coords))
        
        return (x_min, y_min, x_max, y_max)
    
    def get_current_effects(self) -> Dict[str, float]:
        if not self.is_face_detected:
            return {
                'distortion': 0.1,
                'reverb': 0.3,
                'brightness': 0.5,
                'emotion': 'neutral'
            }
        
        mapping = self.emotion_effect_mapping.get(
            self.current_emotion,
            self.emotion_effect_mapping['neutral']
        )
        
        return {
            'distortion': mapping['distortion'],
            'reverb': mapping['reverb'],
            'brightness': mapping['brightness'],
            'emotion': self.current_emotion
        }
    
    def toggle_enabled(self) -> bool:
        self.is_enabled = not self.is_enabled
        return self.is_enabled
    
    def release(self):
        self.face_mesh.close()


class EmotionVisualizer:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        
        self.panel_x = width - 200
        self.panel_y = int(height * 0.45)
        self.panel_width = 190
        self.panel_height = 120
        
        self.is_enabled = True
        
        self.emotion_icons = {
            'happy': '😊',
            'sad': '😢',
            'angry': '😠',
            'surprised': '😮',
            'fearful': '😨',
            'disgusted': '🤢',
            'neutral': '😐'
        }
    
    def render(self, img: np.ndarray, emotion_state: Optional[EmotionState]) -> np.ndarray:
        if not self.is_enabled:
            return img
        
        overlay = img.copy()
        
        cv2.rectangle(
            overlay,
            (self.panel_x, self.panel_y),
            (self.panel_x + self.panel_width, self.panel_y + self.panel_height),
            (30, 30, 30),
            -1
        )
        
        cv2.rectangle(
            overlay,
            (self.panel_x, self.panel_y),
            (self.panel_x + self.panel_width, self.panel_y + self.panel_height),
            (255, 150, 100),
            2
        )
        
        cv2.putText(
            overlay,
            "🎭 表情音色",
            (self.panel_x + 10, self.panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 150, 100),
            2
        )
        
        if emotion_state:
            emotion = emotion_state.emotion
            icon = self.emotion_icons.get(emotion, '😐')
            
            cv2.putText(
                overlay,
                f"{icon} {emotion}",
                (self.panel_x + 10, self.panel_y + 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            dist_bar = int(emotion_state.distortion * 80)
            cv2.rectangle(
                overlay,
                (self.panel_x + 10, self.panel_y + 70),
                (self.panel_x + 90, self.panel_y + 80),
                (50, 50, 50),
                -1
            )
            cv2.rectangle(
                overlay,
                (self.panel_x + 10, self.panel_y + 70),
                (self.panel_x + 10 + dist_bar, self.panel_y + 80),
                (255, 100, 100),
                -1
            )
            cv2.putText(
                overlay,
                "失真",
                (self.panel_x + 100, self.panel_y + 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (180, 180, 180),
                1
            )
            
            reverb_bar = int(emotion_state.reverb * 80)
            cv2.rectangle(
                overlay,
                (self.panel_x + 10, self.panel_y + 88),
                (self.panel_x + 90, self.panel_y + 98),
                (50, 50, 50),
                -1
            )
            cv2.rectangle(
                overlay,
                (self.panel_x + 10, self.panel_y + 88),
                (self.panel_x + 10 + reverb_bar, self.panel_y + 98),
                (100, 200, 255),
                -1
            )
            cv2.putText(
                overlay,
                "混响",
                (self.panel_x + 100, self.panel_y + 96),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (180, 180, 180),
                1
            )
        else:
            cv2.putText(
                overlay,
                "未检测到面部",
                (self.panel_x + 10, self.panel_y + 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (150, 150, 150),
                1
            )
        
        alpha = 0.8
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def toggle_enabled(self) -> bool:
        self.is_enabled = not self.is_enabled
        return self.is_enabled
