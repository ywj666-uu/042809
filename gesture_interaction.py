import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass, field
from collections import deque
import time
import math


@dataclass
class GestureState:
    is_plucking: bool = False
    pluck_velocity: float = 0.0
    pluck_direction: str = 'none'
    
    hand_position: Tuple[float, float] = (0.0, 0.0)
    hand_velocity: Tuple[float, float] = (0.0, 0.0)
    
    finger_extended: List[bool] = field(default_factory=lambda: [False] * 5)
    pinch_strength: float = 0.0
    
    pitch_offset: float = 0.0
    volume_modifier: float = 1.0
    
    timestamp: float = 0.0


@dataclass
class VisualEffect:
    effect_type: str
    position: Tuple[int, int]
    size: float
    color: Tuple[int, int, int]
    opacity: float
    duration: float
    start_time: float
    params: Dict[str, Any] = field(default_factory=dict)


class VirtualPickDetector:
    FINGER_TIPS = [4, 8, 12, 16, 20]
    FINGER_PIPS = [3, 6, 10, 14, 18]
    FINGER_MCPS = [2, 5, 9, 13, 17]
    
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    WRIST = 0
    
    def __init__(
        self,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
        max_num_hands: int = 2
    ):
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.max_num_hands = max_num_hands
        
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        self.position_history: Dict[int, deque] = {}
        self.velocity_history: Dict[int, deque] = {}
        
        for hand_idx in range(max_num_hands):
            self.position_history[hand_idx] = deque(maxlen=10)
            self.velocity_history[hand_idx] = deque(maxlen=10)
        
        self.last_pluck_time: float = 0.0
        self.pluck_cooldown: float = 0.1
        
        self.gesture_state: Optional[GestureState] = None
        self.hand_landmarks: Optional[Any] = None
        
        self.pluck_threshold: float = 15.0
        self.pinch_threshold: float = 0.08
    
    def process_frame(
        self,
        img: np.ndarray,
        draw: bool = True
    ) -> Tuple[np.ndarray, Optional[GestureState], Optional[GestureState]]:
        h, w, _ = img.shape
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        
        left_state: Optional[GestureState] = None
        right_state: Optional[GestureState] = None
        
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_idx, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                hand_label = handedness.classification[0].label
                
                state = self._analyze_hand(
                    hand_landmarks, 
                    hand_idx, 
                    hand_label,
                    w, h
                )
                
                if hand_label == 'Left':
                    left_state = state
                else:
                    right_state = state
                
                if draw:
                    self.mp_draw.draw_landmarks(
                        img, 
                        hand_landmarks, 
                        self.mp_hands.HAND_CONNECTIONS
                    )
        
        return img, left_state, right_state
    
    def _analyze_hand(
        self,
        hand_landmarks,
        hand_idx: int,
        hand_label: str,
        img_width: int,
        img_height: int
    ) -> GestureState:
        state = GestureState()
        state.timestamp = time.time()
        
        landmarks = hand_landmarks.landmark
        
        wrist = landmarks[self.WRIST]
        center_x = int(wrist.x * img_width)
        center_y = int(wrist.y * img_height)
        
        state.hand_position = (center_x, center_y)
        
        history = self.position_history.get(hand_idx, deque(maxlen=10))
        history.append((center_x, center_y))
        
        if len(history) >= 2:
            dx = center_x - history[-2][0]
            dy = center_y - history[-2][1]
            state.hand_velocity = (dx, dy)
            
            velocity_magnitude = math.sqrt(dx**2 + dy**2)
            
            current_time = time.time()
            if (velocity_magnitude > self.pluck_threshold and 
                current_time - self.last_pluck_time > self.pluck_cooldown):
                state.is_plucking = True
                state.pluck_velocity = min(1.0, velocity_magnitude / 100.0)
                
                if abs(dx) > abs(dy):
                    state.pluck_direction = 'right' if dx > 0 else 'left'
                else:
                    state.pluck_direction = 'down' if dy > 0 else 'up'
                
                self.last_pluck_time = current_time
        
        state.finger_extended = self._check_fingers_extended(landmarks)
        
        state.pinch_strength = self._calculate_pinch_strength(landmarks, img_width)
        
        state.pitch_offset = self._calculate_pitch_offset(landmarks, hand_label)
        
        state.volume_modifier = self._calculate_volume_modifier(landmarks, state.finger_extended)
        
        return state
    
    def _check_fingers_extended(self, landmarks) -> List[bool]:
        extended = [False] * 5
        
        for finger_idx in range(5):
            if finger_idx == 0:
                tip_idx = self.THUMB_TIP
                mcp_idx = self.FINGER_MCPS[0]
                pip_idx = self.FINGER_PIPS[0]
                
                tip = landmarks[tip_idx]
                mcp = landmarks[mcp_idx]
                pip = landmarks[pip_idx]
                
                dist_tip_mcp = math.sqrt((tip.x - mcp.x)**2 + (tip.y - mcp.y)**2)
                dist_pip_mcp = math.sqrt((pip.x - mcp.x)**2 + (pip.y - mcp.y)**2)
                
                extended[finger_idx] = dist_tip_mcp > dist_pip_mcp * 1.5
            else:
                tip_idx = self.FINGER_TIPS[finger_idx]
                pip_idx = self.FINGER_PIPS[finger_idx]
                mcp_idx = self.FINGER_MCPS[finger_idx]
                
                tip_y = landmarks[tip_idx].y
                pip_y = landmarks[pip_idx].y
                mcp_y = landmarks[mcp_idx].y
                
                extended[finger_idx] = tip_y < pip_y and tip_y < mcp_y
        
        return extended
    
    def _calculate_pinch_strength(
        self, 
        landmarks, 
        img_width: int
    ) -> float:
        thumb_tip = landmarks[self.THUMB_TIP]
        index_tip = landmarks[self.INDEX_TIP]
        
        dist = math.sqrt(
            (thumb_tip.x - index_tip.x)**2 + 
            (thumb_tip.y - index_tip.y)**2
        )
        
        normalized_dist = dist * img_width
        
        if normalized_dist < self.pinch_threshold * img_width:
            strength = 1.0 - (normalized_dist / (self.pinch_threshold * img_width))
            return max(0.0, min(1.0, strength))
        else:
            return 0.0
    
    def _calculate_pitch_offset(
        self,
        landmarks,
        hand_label: str
    ) -> float:
        wrist = landmarks[self.WRIST]
        index_tip = landmarks[self.INDEX_TIP]
        middle_tip = landmarks[self.MIDDLE_TIP]
        
        avg_y = (index_tip.y + middle_tip.y) / 2
        relative_y = avg_y - wrist.y
        
        if hand_label == 'Right':
            offset = relative_y * 24
        else:
            offset = -relative_y * 24
        
        return max(-12.0, min(12.0, offset))
    
    def _calculate_volume_modifier(
        self,
        landmarks,
        fingers_extended: List[bool]
    ) -> float:
        extended_count = sum(fingers_extended)
        
        modifier = 0.3 + 0.7 * (extended_count / 5.0)
        
        return max(0.1, min(1.0, modifier))
    
    def release(self):
        self.hands.close()


class AREffectsRenderer:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        
        self.active_effects: deque = deque()
        self.effect_history: deque = deque(maxlen=100)
        
        self.colors = {
            'pluck': (0, 255, 255),
            'pluck_up': (0, 255, 100),
            'pluck_down': (255, 100, 0),
            'pinch': (255, 0, 255),
            'note': (100, 200, 255),
            'building': (180, 140, 80),
            'wave': (0, 150, 255),
            'ripple': (255, 255, 0),
        }
    
    def trigger_pluck_effect(
        self,
        position: Tuple[int, int],
        direction: str,
        velocity: float,
        color: Optional[Tuple[int, int, int]] = None
    ):
        effect_key = f'pluck_{direction}'
        effect_color = color or self.colors.get(effect_key, self.colors['pluck'])
        
        effect = VisualEffect(
            effect_type='pluck',
            position=position,
            size=20.0 + velocity * 50.0,
            color=effect_color,
            opacity=0.8 + velocity * 0.2,
            duration=0.3 + velocity * 0.3,
            start_time=time.time(),
            params={'direction': direction, 'velocity': velocity}
        )
        
        self.active_effects.append(effect)
        self.effect_history.append(effect)
    
    def trigger_note_effect(
        self,
        position: Tuple[int, int],
        frequency: float,
        volume: float,
        note_name: str,
        landmark_color: Optional[Tuple[int, int, int]] = None
    ):
        base_color = landmark_color or self.colors['note']
        
        effect = VisualEffect(
            effect_type='note',
            position=position,
            size=30.0 + volume * 40.0,
            color=base_color,
            opacity=0.7 + volume * 0.3,
            duration=0.4 + volume * 0.4,
            start_time=time.time(),
            params={'frequency': frequency, 'note_name': note_name, 'volume': volume}
        )
        
        self.active_effects.append(effect)
        
        self._trigger_ripple_effect(position, volume, base_color)
    
    def _trigger_ripple_effect(
        self,
        position: Tuple[int, int],
        volume: float,
        color: Tuple[int, int, int]
    ):
        for i in range(3):
            effect = VisualEffect(
                effect_type='ripple',
                position=position,
                size=10.0,
                color=color,
                opacity=0.5 - i * 0.15,
                duration=0.5 + i * 0.2,
                start_time=time.time() + i * 0.1,
                params={'max_size': 80.0 + volume * 100.0, 'wave_idx': i}
            )
            self.active_effects.append(effect)
    
    def trigger_pinch_effect(
        self,
        position: Tuple[int, int],
        strength: float
    ):
        effect = VisualEffect(
            effect_type='pinch',
            position=position,
            size=15.0 + strength * 25.0,
            color=self.colors['pinch'],
            opacity=0.6 + strength * 0.4,
            duration=0.2,
            start_time=time.time(),
            params={'strength': strength}
        )
        self.active_effects.append(effect)
    
    def trigger_building_highlight(
        self,
        bounding_box: Tuple[int, int, int, int],
        landmark_name: str,
        confidence: float,
        color: Tuple[int, int, int]
    ):
        x1, y1, x2, y2 = bounding_box
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        effect = VisualEffect(
            effect_type='building_highlight',
            position=(center_x, center_y),
            size=1.0,
            color=color,
            opacity=0.3 + confidence * 0.5,
            duration=0.1,
            start_time=time.time(),
            params={
                'bounding_box': bounding_box,
                'landmark_name': landmark_name,
                'confidence': confidence
            }
        )
        self.active_effects.append(effect)
    
    def trigger_waveform_effect(
        self,
        start_position: Tuple[int, int],
        direction: Tuple[int, int],
        length: float,
        color: Tuple[int, int, int]
    ):
        effect = VisualEffect(
            effect_type='waveform',
            position=start_position,
            size=length,
            color=color,
            opacity=0.7,
            duration=0.4,
            start_time=time.time(),
            params={'direction': direction}
        )
        self.active_effects.append(effect)
    
    def render(self, img: np.ndarray) -> np.ndarray:
        current_time = time.time()
        
        overlay = img.copy()
        h, w = overlay.shape[:2]
        
        to_remove = []
        
        for i, effect in enumerate(self.active_effects):
            elapsed = current_time - effect.start_time
            
            if elapsed < 0:
                continue
            
            if elapsed > effect.duration:
                to_remove.append(i)
                continue
            
            progress = elapsed / effect.duration
            
            if effect.effect_type == 'pluck':
                self._render_pluck_effect(overlay, effect, progress)
            
            elif effect.effect_type == 'note':
                self._render_note_effect(overlay, effect, progress)
            
            elif effect.effect_type == 'ripple':
                self._render_ripple_effect(overlay, effect, progress)
            
            elif effect.effect_type == 'pinch':
                self._render_pinch_effect(overlay, effect, progress)
            
            elif effect.effect_type == 'building_highlight':
                self._render_building_highlight(overlay, effect, progress)
            
            elif effect.effect_type == 'waveform':
                self._render_waveform_effect(overlay, effect, progress)
        
        for idx in reversed(to_remove):
            if idx < len(self.active_effects):
                del self.active_effects[idx]
        
        alpha = 0.8
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def _render_pluck_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        import cv2
        
        x, y = effect.position
        direction = effect.params.get('direction', 'none')
        velocity = effect.params.get('velocity', 0.5)
        
        current_size = int(effect.size * (1 - progress * 0.5))
        fade_alpha = effect.opacity * (1 - progress)
        
        color_with_alpha = tuple(
            int(c * fade_alpha) for c in effect.color
        )
        
        if direction in ['up', 'down']:
            line_length = int(50 + velocity * 100)
            sign = 1 if direction == 'down' else -1
            
            cv2.line(
                overlay,
                (x, y),
                (x, y + sign * line_length),
                effect.color,
                max(2, int(velocity * 6))
            )
        else:
            line_length = int(50 + velocity * 100)
            sign = 1 if direction == 'right' else -1
            
            cv2.line(
                overlay,
                (x, y),
                (x + sign * line_length, y),
                effect.color,
                max(2, int(velocity * 6))
            )
        
        cv2.circle(
            overlay,
            (x, y),
            current_size,
            effect.color,
            max(1, int(velocity * 4))
        )
    
    def _render_note_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        import cv2
        
        x, y = effect.position
        note_name = effect.params.get('note_name', '')
        frequency = effect.params.get('frequency', 0)
        volume = effect.params.get('volume', 0.5)
        
        current_size = int(effect.size * (1 + progress * 0.5))
        fade_alpha = effect.opacity * (1 - progress * 0.7)
        
        cv2.circle(
            overlay,
            (x, y),
            current_size,
            effect.color,
            max(1, int(volume * 6))
        )
        
        inner_size = int(current_size * 0.6)
        cv2.circle(
            overlay,
            (x, y),
            inner_size,
            effect.color,
            -1
        )
        
        if note_name and progress < 0.7:
            text = f"{note_name} ({int(frequency)}Hz)"
            cv2.putText(
                overlay,
                text,
                (x - 60, y - current_size - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                effect.color,
                2
            )
    
    def _render_ripple_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        import cv2
        
        x, y = effect.position
        max_size = effect.params.get('max_size', 100.0)
        
        current_size = int(max_size * progress)
        fade_alpha = effect.opacity * (1 - progress)
        
        color_with_alpha = tuple(
            int(c * fade_alpha) for c in effect.color
        )
        
        thickness = max(1, int((1 - progress) * 4))
        
        cv2.circle(
            overlay,
            (x, y),
            current_size,
            effect.color,
            thickness
        )
    
    def _render_pinch_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        import cv2
        
        x, y = effect.position
        strength = effect.params.get('strength', 0.5)
        
        current_size = int(effect.size * (1 - progress * 0.8))
        
        inner_size = int(current_size * 0.5)
        
        cv2.circle(
            overlay,
            (x, y),
            current_size,
            effect.color,
            2
        )
        
        cv2.circle(
            overlay,
            (x, y),
            inner_size,
            effect.color,
            -1
        )
    
    def _render_building_highlight(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        import cv2
        
        params = effect.params
        bounding_box = params.get('bounding_box', (0, 0, 100, 100))
        landmark_name = params.get('landmark_name', '')
        confidence = params.get('confidence', 0.5)
        
        x1, y1, x2, y2 = bounding_box
        
        pulse_size = int(10 * math.sin(progress * math.pi * 2))
        
        cv2.rectangle(
            overlay,
            (x1 - pulse_size, y1 - pulse_size),
            (x2 + pulse_size, y2 + pulse_size),
            effect.color,
            max(2, int(confidence * 5))
        )
        
        corners = [
            (x1, y1), (x2, y1),
            (x1, y2), (x2, y2)
        ]
        
        corner_size = int(8 + confidence * 10)
        
        for cx, cy in corners:
            cv2.circle(
                overlay,
                (cx, cy),
                corner_size,
                effect.color,
                -1
            )
        
        if landmark_name:
            text = f"{landmark_name} ({confidence:.1%})"
            cv2.putText(
                overlay,
                text,
                (x1, y1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                effect.color,
                2
            )
    
    def _render_waveform_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        import cv2
        
        x, y = effect.position
        direction = effect.params.get('direction', (1, 0))
        
        dx, dy = direction
        length = int(effect.size * progress)
        
        num_points = 20
        points = []
        
        for i in range(num_points):
            t = i / (num_points - 1)
            px = int(x + dx * length * t)
            py = int(y + dy * length * t + math.sin(t * 4 * math.pi + progress * 10) * 10)
            points.append((px, py))
        
        if len(points) >= 2:
            points_array = np.array(points, np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                overlay,
                [points_array],
                False,
                effect.color,
                3
            )
    
    def clear_effects(self):
        self.active_effects.clear()


class GestureInteractionEngine:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720
    ):
        self.width = width
        self.height = height
        
        self.pick_detector = VirtualPickDetector(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.effects_renderer = AREffectsRenderer(width, height)
        
        self.left_hand_state: Optional[GestureState] = None
        self.right_hand_state: Optional[GestureState] = None
        
        self.on_pluck_callback: Optional[Callable] = None
        self.on_pitch_change_callback: Optional[Callable] = None
        
        self.last_pluck_velocity: float = 0.0
        self.current_pitch_offset: float = 0.0
        
        self.landmark_color: Optional[Tuple[int, int, int]] = None
        self.landmark_name: str = ''
    
    def process_frame(
        self,
        img: np.ndarray,
        draw_effects: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        img, left_state, right_state = self.pick_detector.process_frame(
            img, draw=True
        )
        
        self.left_hand_state = left_state
        self.right_hand_state = right_state
        
        interaction_info = {
            'left_hand': self._state_to_dict(left_state),
            'right_hand': self._state_to_dict(right_state),
            'should_play_note': False,
            'pluck_velocity': 0.0,
            'pitch_offset': 0.0,
            'volume_modifier': 1.0,
        }
        
        if right_state and right_state.is_plucking:
            self.last_pluck_velocity = right_state.pluck_velocity
            
            interaction_info['should_play_note'] = True
            interaction_info['pluck_velocity'] = right_state.pluck_velocity
            interaction_info['volume_modifier'] = right_state.volume_modifier
            
            self.effects_renderer.trigger_pluck_effect(
                position=right_state.hand_position,
                direction=right_state.pluck_direction,
                velocity=right_state.pluck_velocity,
                color=self.landmark_color
            )
            
            if self.on_pluck_callback:
                self.on_pluck_callback(
                    right_state.pluck_velocity,
                    right_state.pluck_direction
                )
        
        if left_state:
            self.current_pitch_offset = left_state.pitch_offset
            interaction_info['pitch_offset'] = left_state.pitch_offset
            
            if left_state.pinch_strength > 0.3:
                self.effects_renderer.trigger_pinch_effect(
                    position=left_state.hand_position,
                    strength=left_state.pinch_strength
                )
        
        if draw_effects:
            img = self.effects_renderer.render(img)
        
        return img, interaction_info
    
    def _state_to_dict(self, state: Optional[GestureState]) -> Dict[str, Any]:
        if state is None:
            return {'detected': False}
        
        return {
            'detected': True,
            'position': state.hand_position,
            'velocity': state.hand_velocity,
            'is_plucking': state.is_plucking,
            'pluck_velocity': state.pluck_velocity,
            'pluck_direction': state.pluck_direction,
            'pitch_offset': state.pitch_offset,
            'volume_modifier': state.volume_modifier,
            'pinch_strength': state.pinch_strength,
            'fingers_extended': state.finger_extended,
        }
    
    def trigger_note_visual(
        self,
        position: Tuple[int, int],
        frequency: float,
        volume: float,
        note_name: str
    ):
        self.effects_renderer.trigger_note_effect(
            position=position,
            frequency=frequency,
            volume=volume,
            note_name=note_name,
            landmark_color=self.landmark_color
        )
    
    def update_landmark_info(
        self,
        landmark_name: str,
        color: Optional[Tuple[int, int, int]] = None
    ):
        self.landmark_name = landmark_name
        self.landmark_color = color
    
    def trigger_building_highlight(
        self,
        bounding_box: Tuple[int, int, int, int],
        landmark_name: str,
        confidence: float,
        color: Tuple[int, int, int]
    ):
        self.effects_renderer.trigger_building_highlight(
            bounding_box=bounding_box,
            landmark_name=landmark_name,
            confidence=confidence,
            color=color
        )
    
    def set_pluck_callback(self, callback: Callable):
        self.on_pluck_callback = callback
    
    def release(self):
        self.pick_detector.release()
