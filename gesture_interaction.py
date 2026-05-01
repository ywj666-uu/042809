import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple, Optional, List, Any, Callable, Hashable
from dataclasses import dataclass, field, replace
from collections import deque
from functools import lru_cache
import time
import math


@dataclass(frozen=True)
class GestureConfig:
    HISTORY_MAXLEN: int = 10
    PLUCK_COOLDOWN: float = 0.1
    PLUCK_THRESHOLD: float = 15.0
    PINCH_THRESHOLD: float = 0.08
    VELOCITY_NORMALIZATION: float = 100.0
    PITCH_OFFSET_MULTIPLIER: float = 24.0
    PITCH_OFFSET_MIN: float = -12.0
    PITCH_OFFSET_MAX: float = 12.0
    THUMB_EXTENSION_RATIO: float = 1.5
    VOLUME_BASE: float = 0.3
    VOLUME_RANGE: float = 0.7
    VOLUME_MIN: float = 0.1
    VOLUME_MAX: float = 1.0
    PINCH_VOLUME_THRESHOLD: float = 0.3
    MIN_DETECTION_CONFIDENCE: float = 0.7
    MIN_TRACKING_CONFIDENCE: float = 0.5
    MAX_NUM_HANDS: int = 2


@dataclass(frozen=True)
class RenderConfig:
    EFFECT_HISTORY_MAXLEN: int = 100
    OVERLAY_ALPHA: float = 0.8
    TEXT_PROGRESS_THRESHOLD: float = 0.7
    FONT_FAMILY: int = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE_SMALL: float = 0.6
    FONT_SCALE_MEDIUM: float = 0.7
    LINE_THICKNESS_DEFAULT: int = 2
    TEXT_OFFSET_X: int = 60
    TEXT_OFFSET_Y: int = 15


@dataclass(frozen=True)
class EffectConfig:
    PLUCK_BASE_SIZE: float = 20.0
    PLUCK_VELOCITY_SIZE_SCALE: float = 50.0
    PLUCK_BASE_OPACITY: float = 0.8
    PLUCK_VELOCITY_OPACITY_SCALE: float = 0.2
    PLUCK_BASE_DURATION: float = 0.3
    PLUCK_VELOCITY_DURATION_SCALE: float = 0.3
    PLUCK_LINE_BASE: int = 50
    PLUCK_LINE_VELOCITY_SCALE: float = 100.0
    PLUCK_LINE_WIDTH_BASE: int = 2
    PLUCK_LINE_WIDTH_SCALE: float = 6.0
    PLUCK_CIRCLE_WIDTH_BASE: int = 1
    PLUCK_CIRCLE_WIDTH_SCALE: float = 4.0
    PLUCK_SIZE_PROGRESS_DECAY: float = 0.5
    PLUCK_OPACITY_PROGRESS_DECAY: float = 1.0

    NOTE_BASE_SIZE: float = 30.0
    NOTE_VOLUME_SIZE_SCALE: float = 40.0
    NOTE_BASE_OPACITY: float = 0.7
    NOTE_VOLUME_OPACITY_SCALE: float = 0.3
    NOTE_BASE_DURATION: float = 0.4
    NOTE_VOLUME_DURATION_SCALE: float = 0.4
    NOTE_SIZE_PROGRESS_GROWTH: float = 0.5
    NOTE_OPACITY_PROGRESS_DECAY: float = 0.7
    NOTE_CIRCLE_WIDTH_BASE: int = 1
    NOTE_CIRCLE_WIDTH_SCALE: float = 6.0
    NOTE_INNER_RATIO: float = 0.6

    RIPPLE_BASE_SIZE: float = 10.0
    RIPPLE_BASE_OPACITY: float = 0.5
    RIPPLE_OPACITY_DECREMENT: float = 0.15
    RIPPLE_BASE_DURATION: float = 0.5
    RIPPLE_DURATION_INCREMENT: float = 0.2
    RIPPLE_START_DELAY: float = 0.1
    RIPPLE_MAX_SIZE_BASE: float = 80.0
    RIPPLE_MAX_SIZE_VOLUME_SCALE: float = 100.0
    RIPPLE_THICKNESS_BASE: int = 1
    RIPPLE_THICKNESS_SCALE: float = 4.0
    RIPPLE_WAVE_COUNT: int = 3

    PINCH_BASE_SIZE: float = 15.0
    PINCH_STRENGTH_SIZE_SCALE: float = 25.0
    PINCH_BASE_OPACITY: float = 0.6
    PINCH_STRENGTH_OPACITY_SCALE: float = 0.4
    PINCH_DURATION: float = 0.2
    PINCH_SIZE_PROGRESS_DECAY: float = 0.8
    PINCH_INNER_RATIO: float = 0.5
    PINCH_OUTER_WIDTH: int = 2
    PINCH_INNER_FILLED: int = -1

    BUILDING_BASE_OPACITY: float = 0.3
    BUILDING_CONFIDENCE_OPACITY_SCALE: float = 0.5
    BUILDING_DURATION: float = 0.1
    BUILDING_PULSE_AMPLITUDE: int = 10
    BUILDING_PULSE_FREQUENCY: float = 2.0
    BUILDING_BORDER_WIDTH_BASE: int = 2
    BUILDING_BORDER_WIDTH_SCALE: float = 5.0
    BUILDING_CORNER_SIZE_BASE: int = 8
    BUILDING_CORNER_SIZE_SCALE: float = 10.0
    BUILDING_TEXT_OFFSET_Y: int = 15

    WAVEFORM_BASE_OPACITY: float = 0.7
    WAVEFORM_DURATION: float = 0.4
    WAVEFORM_NUM_POINTS: int = 20
    WAVEFORM_AMPLITUDE: float = 10.0
    WAVEFORM_FREQUENCY: float = 4.0
    WAVEFORM_PHASE_SCALE: float = 10.0
    WAVEFORM_LINE_WIDTH: int = 3


@dataclass(frozen=True)
class ColorConfig:
    PLUCK: Tuple[int, int, int] = (0, 255, 255)
    PLUCK_UP: Tuple[int, int, int] = (0, 255, 100)
    PLUCK_DOWN: Tuple[int, int, int] = (255, 100, 0)
    PINCH: Tuple[int, int, int] = (255, 0, 255)
    NOTE: Tuple[int, int, int] = (100, 200, 255)
    BUILDING: Tuple[int, int, int] = (180, 140, 80)
    WAVE: Tuple[int, int, int] = (0, 150, 255)
    RIPPLE: Tuple[int, int, int] = (255, 255, 0)


@dataclass
class CachedRenderProps:
    current_size: int = 0
    inner_size: int = 0
    fade_alpha: float = 1.0
    color_faded: Tuple[int, int, int] = (0, 0, 0)
    line_length: int = 0
    line_width: int = 0
    circle_width: int = 0
    pulse_size: int = 0
    corner_size: int = 0
    border_width: int = 0

    def is_valid(self) -> bool:
        return self.current_size > 0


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

    _cached_props: Dict[float, CachedRenderProps] = field(default_factory=dict, repr=False)
    _effect_config: EffectConfig = field(default_factory=EffectConfig, repr=False)
    _color_config: ColorConfig = field(default_factory=ColorConfig, repr=False)

    def set_configs(self, effect_config: EffectConfig, color_config: ColorConfig):
        self._effect_config = effect_config
        self._color_config = color_config

    def get_cached_props(self, progress: float) -> CachedRenderProps:
        rounded_progress = round(progress, 3)
        if rounded_progress in self._cached_props:
            return self._cached_props[rounded_progress]

        props = self._calculate_render_props(progress)
        self._cached_props[rounded_progress] = props
        return props

    def _calculate_render_props(self, progress: float) -> CachedRenderProps:
        config = self._effect_config
        props = CachedRenderProps()

        if self.effect_type == 'pluck':
            velocity = self.params.get('velocity', 0.5)
            props.current_size = int(self.size * (1 - progress * config.PLUCK_SIZE_PROGRESS_DECAY))
            props.fade_alpha = self.opacity * (1 - progress * config.PLUCK_OPACITY_PROGRESS_DECAY)
            props.color_faded = self._interpolate_color_alpha(self.color, props.fade_alpha)
            props.line_length = int(config.PLUCK_LINE_BASE + velocity * config.PLUCK_LINE_VELOCITY_SCALE)
            props.line_width = max(config.PLUCK_LINE_WIDTH_BASE, int(velocity * config.PLUCK_LINE_WIDTH_SCALE))
            props.circle_width = max(config.PLUCK_CIRCLE_WIDTH_BASE, int(velocity * config.PLUCK_CIRCLE_WIDTH_SCALE))

        elif self.effect_type == 'note':
            volume = self.params.get('volume', 0.5)
            props.current_size = int(self.size * (1 + progress * config.NOTE_SIZE_PROGRESS_GROWTH))
            props.fade_alpha = self.opacity * (1 - progress * config.NOTE_OPACITY_PROGRESS_DECAY)
            props.inner_size = int(props.current_size * config.NOTE_INNER_RATIO)
            props.line_width = max(config.NOTE_CIRCLE_WIDTH_BASE, int(volume * config.NOTE_CIRCLE_WIDTH_SCALE))

        elif self.effect_type == 'ripple':
            max_size = self.params.get('max_size', config.RIPPLE_MAX_SIZE_BASE)
            props.current_size = int(max_size * progress)
            props.fade_alpha = self.opacity * (1 - progress)
            props.color_faded = self._interpolate_color_alpha(self.color, props.fade_alpha)
            props.line_width = max(config.RIPPLE_THICKNESS_BASE, int((1 - progress) * config.RIPPLE_THICKNESS_SCALE))

        elif self.effect_type == 'pinch':
            props.current_size = int(self.size * (1 - progress * config.PINCH_SIZE_PROGRESS_DECAY))
            props.inner_size = int(props.current_size * config.PINCH_INNER_RATIO)

        elif self.effect_type == 'building_highlight':
            confidence = self.params.get('confidence', 0.5)
            props.pulse_size = int(config.BUILDING_PULSE_AMPLITUDE * math.sin(progress * math.pi * config.BUILDING_PULSE_FREQUENCY))
            props.border_width = max(config.BUILDING_BORDER_WIDTH_BASE, int(confidence * config.BUILDING_BORDER_WIDTH_SCALE))
            props.corner_size = int(config.BUILDING_CORNER_SIZE_BASE + confidence * config.BUILDING_CORNER_SIZE_SCALE)

        return props

    @staticmethod
    def _interpolate_color_alpha(color: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int]:
        clamped_alpha = max(0.0, min(1.0, alpha))
        return tuple(int(c * clamped_alpha) for c in color)

    def should_show_text(self, progress: float, config: RenderConfig) -> bool:
        return progress < config.TEXT_PROGRESS_THRESHOLD

    def get_text_position(self, center: Tuple[int, int], current_size: int, config: RenderConfig) -> Tuple[int, int]:
        x, y = center
        return (x - config.TEXT_OFFSET_X, y - current_size - config.TEXT_OFFSET_Y)

    def get_corners(self) -> List[Tuple[int, int]]:
        if self.effect_type != 'building_highlight':
            return []
        bbox = self.params.get('bounding_box', (0, 0, 100, 100))
        x1, y1, x2, y2 = bbox
        return [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]

    def get_text_label(self, config: RenderConfig) -> str:
        if self.effect_type == 'note':
            note_name = self.params.get('note_name', '')
            frequency = self.params.get('frequency', 0)
            if note_name:
                return f"{note_name} ({int(frequency)}Hz)"
        elif self.effect_type == 'building_highlight':
            landmark_name = self.params.get('landmark_name', '')
            confidence = self.params.get('confidence', 0.5)
            if landmark_name:
                return f"{landmark_name} ({confidence:.1%})"
        return ""

    def get_bounding_box(self) -> Tuple[int, int, int, int]:
        return self.params.get('bounding_box', (0, 0, 100, 100))


class GeometryCache:
    @staticmethod
    @lru_cache(maxsize=128)
    def calculate_waveform_points_cached(
        start_x: int,
        start_y: int,
        dx: float,
        dy: float,
        length: float,
        progress: float,
        num_points: int,
        amplitude: float,
        frequency: float,
        phase_scale: float
    ) -> Tuple[Tuple[int, int], ...]:
        points = []
        for i in range(num_points):
            t = i / (num_points - 1)
            px = int(start_x + dx * length * t)
            py = int(start_y + dy * length * t + math.sin(t * frequency * math.pi + progress * phase_scale) * amplitude)
            points.append((px, py))
        return tuple(points)

    @staticmethod
    @lru_cache(maxsize=256)
    def interpolate_color_cached(
        color_r: int,
        color_g: int,
        color_b: int,
        alpha: float
    ) -> Tuple[int, int, int]:
        clamped_alpha = max(0.0, min(1.0, alpha))
        return (
            int(color_r * clamped_alpha),
            int(color_g * clamped_alpha),
            int(color_b * clamped_alpha)
        )

    @staticmethod
    @lru_cache(maxsize=64)
    def calculate_pulse_size_cached(
        progress: float,
        amplitude: float,
        frequency: float
    ) -> int:
        return int(amplitude * math.sin(progress * math.pi * frequency))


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
        config: Optional[GestureConfig] = None
    ):
        self.config = config or GestureConfig()

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=self.config.MAX_NUM_HANDS,
            min_detection_confidence=self.config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=self.config.MIN_TRACKING_CONFIDENCE
        )
        self.mp_draw = mp.solutions.drawing_utils

        self.position_history: Dict[int, deque] = {}
        self.velocity_history: Dict[int, deque] = {}

        for hand_idx in range(self.config.MAX_NUM_HANDS):
            self.position_history[hand_idx] = deque(maxlen=self.config.HISTORY_MAXLEN)
            self.velocity_history[hand_idx] = deque(maxlen=self.config.HISTORY_MAXLEN)

        self.last_pluck_time: float = 0.0
        self.pluck_cooldown: float = self.config.PLUCK_COOLDOWN

        self.gesture_state: Optional[GestureState] = None
        self.hand_landmarks: Optional[Any] = None

        self.pluck_threshold: float = self.config.PLUCK_THRESHOLD
        self.pinch_threshold: float = self.config.PINCH_THRESHOLD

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

        history = self.position_history.get(hand_idx, deque(maxlen=self.config.HISTORY_MAXLEN))
        history.append((center_x, center_y))

        if len(history) >= 2:
            dx = center_x - history[-2][0]
            dy = center_y - history[-2][1]
            state.hand_velocity = (dx, dy)

            velocity_magnitude = math.sqrt(dx ** 2 + dy ** 2)

            current_time = time.time()
            if (velocity_magnitude > self.pluck_threshold and
                    current_time - self.last_pluck_time > self.pluck_cooldown):
                state.is_plucking = True
                state.pluck_velocity = min(1.0, velocity_magnitude / self.config.VELOCITY_NORMALIZATION)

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

                dist_tip_mcp = math.sqrt((tip.x - mcp.x) ** 2 + (tip.y - mcp.y) ** 2)
                dist_pip_mcp = math.sqrt((pip.x - mcp.x) ** 2 + (pip.y - mcp.y) ** 2)

                extended[finger_idx] = dist_tip_mcp > dist_pip_mcp * self.config.THUMB_EXTENSION_RATIO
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
            (thumb_tip.x - index_tip.x) ** 2 +
            (thumb_tip.y - index_tip.y) ** 2
        )

        normalized_dist = dist * img_width
        threshold_pixels = self.pinch_threshold * img_width

        if normalized_dist < threshold_pixels:
            strength = 1.0 - (normalized_dist / threshold_pixels)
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
            offset = relative_y * self.config.PITCH_OFFSET_MULTIPLIER
        else:
            offset = -relative_y * self.config.PITCH_OFFSET_MULTIPLIER

        return max(self.config.PITCH_OFFSET_MIN, min(self.config.PITCH_OFFSET_MAX, offset))

    def _calculate_volume_modifier(
        self,
        landmarks,
        fingers_extended: List[bool]
    ) -> float:
        extended_count = sum(fingers_extended)

        modifier = self.config.VOLUME_BASE + self.config.VOLUME_RANGE * (extended_count / 5.0)

        return max(self.config.VOLUME_MIN, min(self.config.VOLUME_MAX, modifier))

    def release(self):
        self.hands.close()


class AREffectsRenderer:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        render_config: Optional[RenderConfig] = None,
        effect_config: Optional[EffectConfig] = None,
        color_config: Optional[ColorConfig] = None
    ):
        self.width = width
        self.height = height

        self.render_config = render_config or RenderConfig()
        self.effect_config = effect_config or EffectConfig()
        self.color_config = color_config or ColorConfig()

        self.active_effects: deque = deque()
        self.effect_history: deque = deque(maxlen=self.render_config.EFFECT_HISTORY_MAXLEN)

        self.geometry_cache = GeometryCache()

        self._draw_circle = DrawPrimitives.circle
        self._draw_line = DrawPrimitives.line
        self._draw_rect = DrawPrimitives.rectangle
        self._draw_corners = DrawPrimitives.circles
        self._draw_text = DrawPrimitives.text
        self._draw_polyline = DrawPrimitives.polyline
        self._add_weighted = DrawPrimitives.add_weighted

    def trigger_pluck_effect(
        self,
        position: Tuple[int, int],
        direction: str,
        velocity: float,
        color: Optional[Tuple[int, int, int]] = None
    ):
        effect_key = f'pluck_{direction}'
        default_color = getattr(self.color_config, effect_key.upper(), self.color_config.PLUCK)
        effect_color = color or default_color

        effect = VisualEffect(
            effect_type='pluck',
            position=position,
            size=self.effect_config.PLUCK_BASE_SIZE + velocity * self.effect_config.PLUCK_VELOCITY_SIZE_SCALE,
            color=effect_color,
            opacity=self.effect_config.PLUCK_BASE_OPACITY + velocity * self.effect_config.PLUCK_VELOCITY_OPACITY_SCALE,
            duration=self.effect_config.PLUCK_BASE_DURATION + velocity * self.effect_config.PLUCK_VELOCITY_DURATION_SCALE,
            start_time=time.time(),
            params={'direction': direction, 'velocity': velocity}
        )
        effect.set_configs(self.effect_config, self.color_config)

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
        base_color = landmark_color or self.color_config.NOTE

        effect = VisualEffect(
            effect_type='note',
            position=position,
            size=self.effect_config.NOTE_BASE_SIZE + volume * self.effect_config.NOTE_VOLUME_SIZE_SCALE,
            color=base_color,
            opacity=self.effect_config.NOTE_BASE_OPACITY + volume * self.effect_config.NOTE_VOLUME_OPACITY_SCALE,
            duration=self.effect_config.NOTE_BASE_DURATION + volume * self.effect_config.NOTE_VOLUME_DURATION_SCALE,
            start_time=time.time(),
            params={'frequency': frequency, 'note_name': note_name, 'volume': volume}
        )
        effect.set_configs(self.effect_config, self.color_config)

        self.active_effects.append(effect)

        self._trigger_ripple_effect(position, volume, base_color)

    def _trigger_ripple_effect(
        self,
        position: Tuple[int, int],
        volume: float,
        color: Tuple[int, int, int]
    ):
        for i in range(self.effect_config.RIPPLE_WAVE_COUNT):
            effect = VisualEffect(
                effect_type='ripple',
                position=position,
                size=self.effect_config.RIPPLE_BASE_SIZE,
                color=color,
                opacity=self.effect_config.RIPPLE_BASE_OPACITY - i * self.effect_config.RIPPLE_OPACITY_DECREMENT,
                duration=self.effect_config.RIPPLE_BASE_DURATION + i * self.effect_config.RIPPLE_DURATION_INCREMENT,
                start_time=time.time() + i * self.effect_config.RIPPLE_START_DELAY,
                params={
                    'max_size': self.effect_config.RIPPLE_MAX_SIZE_BASE + volume * self.effect_config.RIPPLE_MAX_SIZE_VOLUME_SCALE,
                    'wave_idx': i
                }
            )
            effect.set_configs(self.effect_config, self.color_config)
            self.active_effects.append(effect)

    def trigger_pinch_effect(
        self,
        position: Tuple[int, int],
        strength: float
    ):
        effect = VisualEffect(
            effect_type='pinch',
            position=position,
            size=self.effect_config.PINCH_BASE_SIZE + strength * self.effect_config.PINCH_STRENGTH_SIZE_SCALE,
            color=self.color_config.PINCH,
            opacity=self.effect_config.PINCH_BASE_OPACITY + strength * self.effect_config.PINCH_STRENGTH_OPACITY_SCALE,
            duration=self.effect_config.PINCH_DURATION,
            start_time=time.time(),
            params={'strength': strength}
        )
        effect.set_configs(self.effect_config, self.color_config)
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
            opacity=self.effect_config.BUILDING_BASE_OPACITY + confidence * self.effect_config.BUILDING_CONFIDENCE_OPACITY_SCALE,
            duration=self.effect_config.BUILDING_DURATION,
            start_time=time.time(),
            params={
                'bounding_box': bounding_box,
                'landmark_name': landmark_name,
                'confidence': confidence
            }
        )
        effect.set_configs(self.effect_config, self.color_config)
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
            opacity=self.effect_config.WAVEFORM_BASE_OPACITY,
            duration=self.effect_config.WAVEFORM_DURATION,
            start_time=time.time(),
            params={'direction': direction}
        )
        effect.set_configs(self.effect_config, self.color_config)
        self.active_effects.append(effect)

    def render(self, img: np.ndarray) -> np.ndarray:
        current_time = time.time()

        overlay = img.copy()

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

        return self._add_weighted(overlay, self.render_config.OVERLAY_ALPHA, img, 1 - self.render_config.OVERLAY_ALPHA, 0, img)

    def _render_pluck_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        x, y = effect.position
        direction = effect.params.get('direction', 'none')
        velocity = effect.params.get('velocity', 0.5)

        props = effect.get_cached_props(progress)

        if direction in ['up', 'down']:
            sign = 1 if direction == 'down' else -1
            end_y = y + sign * props.line_length
            self._draw_line(
                overlay,
                (x, y),
                (x, end_y),
                effect.color,
                props.line_width
            )
        else:
            sign = 1 if direction == 'right' else -1
            end_x = x + sign * props.line_length
            self._draw_line(
                overlay,
                (x, y),
                (end_x, y),
                effect.color,
                props.line_width
            )

        self._draw_circle(
            overlay,
            (x, y),
            props.current_size,
            effect.color,
            props.circle_width
        )

    def _render_note_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        x, y = effect.position
        volume = effect.params.get('volume', 0.5)

        props = effect.get_cached_props(progress)

        self._draw_circle(
            overlay,
            (x, y),
            props.current_size,
            effect.color,
            props.line_width
        )

        self._draw_circle(
            overlay,
            (x, y),
            props.inner_size,
            effect.color,
            -1
        )

        text_label = effect.get_text_label(self.render_config)
        if text_label and effect.should_show_text(progress, self.render_config):
            text_pos = effect.get_text_position((x, y), props.current_size, self.render_config)
            self._draw_text(
                overlay,
                text_label,
                text_pos,
                self.render_config.FONT_FAMILY,
                self.render_config.FONT_SCALE_SMALL,
                effect.color,
                self.render_config.LINE_THICKNESS_DEFAULT
            )

    def _render_ripple_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        x, y = effect.position

        props = effect.get_cached_props(progress)

        self._draw_circle(
            overlay,
            (x, y),
            props.current_size,
            effect.color,
            props.line_width
        )

    def _render_pinch_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        x, y = effect.position

        props = effect.get_cached_props(progress)

        self._draw_circle(
            overlay,
            (x, y),
            props.current_size,
            effect.color,
            self.effect_config.PINCH_OUTER_WIDTH
        )

        self._draw_circle(
            overlay,
            (x, y),
            props.inner_size,
            effect.color,
            self.effect_config.PINCH_INNER_FILLED
        )

    def _render_building_highlight(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        confidence = effect.params.get('confidence', 0.5)

        props = effect.get_cached_props(progress)
        bbox = effect.get_bounding_box()
        x1, y1, x2, y2 = bbox

        self._draw_rect(
            overlay,
            (x1 - props.pulse_size, y1 - props.pulse_size),
            (x2 + props.pulse_size, y2 + props.pulse_size),
            effect.color,
            props.border_width
        )

        corners = effect.get_corners()
        self._draw_corners(
            overlay,
            corners,
            props.corner_size,
            effect.color,
            -1
        )

        text_label = effect.get_text_label(self.render_config)
        if text_label:
            self._draw_text(
                overlay,
                text_label,
                (x1, y1 - self.effect_config.BUILDING_TEXT_OFFSET_Y),
                self.render_config.FONT_FAMILY,
                self.render_config.FONT_SCALE_MEDIUM,
                effect.color,
                self.render_config.LINE_THICKNESS_DEFAULT
            )

    def _render_waveform_effect(
        self,
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float
    ):
        x, y = effect.position
        direction = effect.params.get('direction', (1, 0))

        dx, dy = direction
        length = int(effect.size * progress)

        points_tuple = self.geometry_cache.calculate_waveform_points_cached(
            start_x=x,
            start_y=y,
            dx=float(dx),
            dy=float(dy),
            length=float(length),
            progress=round(progress, 3),
            num_points=self.effect_config.WAVEFORM_NUM_POINTS,
            amplitude=self.effect_config.WAVEFORM_AMPLITUDE,
            frequency=self.effect_config.WAVEFORM_FREQUENCY,
            phase_scale=self.effect_config.WAVEFORM_PHASE_SCALE
        )

        if len(points_tuple) >= 2:
            self._draw_polyline(
                overlay,
                [points_tuple],
                False,
                effect.color,
                self.effect_config.WAVEFORM_LINE_WIDTH
            )

    def clear_effects(self):
        self.active_effects.clear()
        GeometryCache.calculate_waveform_points_cached.cache_clear()
        GeometryCache.interpolate_color_cached.cache_clear()
        GeometryCache.calculate_pulse_size_cached.cache_clear()


class DrawPrimitives:
    @staticmethod
    def circle(
        img: np.ndarray,
        center: Tuple[int, int],
        radius: int,
        color: Tuple[int, int, int],
        thickness: int
    ) -> np.ndarray:
        cv2.circle(img, center, radius, color, thickness)
        return img

    @staticmethod
    def line(
        img: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int
    ) -> np.ndarray:
        cv2.line(img, pt1, pt2, color, thickness)
        return img

    @staticmethod
    def rectangle(
        img: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int
    ) -> np.ndarray:
        cv2.rectangle(img, pt1, pt2, color, thickness)
        return img

    @staticmethod
    def circles(
        img: np.ndarray,
        centers: List[Tuple[int, int]],
        radius: int,
        color: Tuple[int, int, int],
        thickness: int
    ) -> np.ndarray:
        for cx, cy in centers:
            cv2.circle(img, (cx, cy), radius, color, thickness)
        return img

    @staticmethod
    def text(
        img: np.ndarray,
        text: str,
        org: Tuple[int, int],
        font_face: int,
        font_scale: float,
        color: Tuple[int, int, int],
        thickness: int
    ) -> np.ndarray:
        cv2.putText(img, text, org, font_face, font_scale, color, thickness)
        return img

    @staticmethod
    def polyline(
        img: np.ndarray,
        pts: Any,
        is_closed: bool,
        color: Tuple[int, int, int],
        thickness: int
    ) -> np.ndarray:
        if isinstance(pts[0], tuple):
            pts_array = np.array(pts[0], np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_array], is_closed, color, thickness)
        else:
            cv2.polylines(img, pts, is_closed, color, thickness)
        return img

    @staticmethod
    def add_weighted(
        src1: np.ndarray,
        alpha: float,
        src2: np.ndarray,
        beta: float,
        gamma: float,
        dst: np.ndarray
    ) -> np.ndarray:
        return cv2.addWeighted(src1, alpha, src2, beta, gamma, dst)


class GestureInteractionEngine:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        gesture_config: Optional[GestureConfig] = None,
        render_config: Optional[RenderConfig] = None,
        effect_config: Optional[EffectConfig] = None,
        color_config: Optional[ColorConfig] = None
    ):
        self.width = width
        self.height = height

        self.gesture_config = gesture_config or GestureConfig()
        self.render_config = render_config or RenderConfig()
        self.effect_config = effect_config or EffectConfig()
        self.color_config = color_config or ColorConfig()

        self.pick_detector = VirtualPickDetector(config=self.gesture_config)
        self.effects_renderer = AREffectsRenderer(
            width, height,
            render_config=self.render_config,
            effect_config=self.effect_config,
            color_config=self.color_config
        )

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

            if left_state.pinch_strength > self.gesture_config.PINCH_VOLUME_THRESHOLD:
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
