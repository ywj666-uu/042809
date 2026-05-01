import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple, Optional, List, Any, Callable
from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class SystemConfig:
    gesture: GestureConfig = field(default_factory=GestureConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    effect: EffectConfig = field(default_factory=EffectConfig)
    color: ColorConfig = field(default_factory=ColorConfig)

    @classmethod
    def create_default(cls) -> 'SystemConfig':
        return cls()

    def with_gesture(self, **kwargs) -> 'SystemConfig':
        new_gesture = GestureConfig(**{
            **self.gesture.__dict__,
            **kwargs
        })
        return SystemConfig(
            gesture=new_gesture,
            render=self.render,
            effect=self.effect,
            color=self.color
        )

    def with_effect(self, **kwargs) -> 'SystemConfig':
        new_effect = EffectConfig(**{
            **self.effect.__dict__,
            **kwargs
        })
        return SystemConfig(
            gesture=self.gesture,
            render=self.render,
            effect=new_effect,
            color=self.color
        )

    def with_color(self, **kwargs) -> 'SystemConfig':
        new_color = ColorConfig(**{
            **self.color.__dict__,
            **kwargs
        })
        return SystemConfig(
            gesture=self.gesture,
            render=self.render,
            effect=self.effect,
            color=new_color
        )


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


@dataclass
class EffectRenderProps:
    current_size: int = 0
    inner_size: int = 0
    fade_alpha: float = 1.0
    line_length: int = 0
    line_width: int = 0
    circle_width: int = 0
    pulse_size: int = 0
    corner_size: int = 0
    border_width: int = 0
    should_show_text: bool = False
    text_label: str = ""
    text_position: Tuple[int, int] = (0, 0)
    bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    corners: List[Tuple[int, int]] = field(default_factory=list)


class GeometryCache:
    @staticmethod
    @lru_cache(maxsize=128)
    def calculate_waveform_points(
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
    @lru_cache(maxsize=64)
    def calculate_pulse_size(
        progress: float,
        amplitude: float,
        frequency: float
    ) -> int:
        return int(amplitude * math.sin(progress * math.pi * frequency))


class EffectRenderer:
    @staticmethod
    def calculate_props(
        effect: VisualEffect,
        progress: float,
        config: SystemConfig
    ) -> EffectRenderProps:
        props = EffectRenderProps()
        effect_config = config.effect
        render_config = config.render

        if effect.effect_type == 'pluck':
            velocity = effect.params.get('velocity', 0.5)
            props.current_size = int(effect.size * (1 - progress * effect_config.PLUCK_SIZE_PROGRESS_DECAY))
            props.fade_alpha = effect.opacity * (1 - progress * effect_config.PLUCK_OPACITY_PROGRESS_DECAY)
            props.line_length = int(effect_config.PLUCK_LINE_BASE + velocity * effect_config.PLUCK_LINE_VELOCITY_SCALE)
            props.line_width = max(effect_config.PLUCK_LINE_WIDTH_BASE, int(velocity * effect_config.PLUCK_LINE_WIDTH_SCALE))
            props.circle_width = max(effect_config.PLUCK_CIRCLE_WIDTH_BASE, int(velocity * effect_config.PLUCK_CIRCLE_WIDTH_SCALE))

        elif effect.effect_type == 'note':
            volume = effect.params.get('volume', 0.5)
            props.current_size = int(effect.size * (1 + progress * effect_config.NOTE_SIZE_PROGRESS_GROWTH))
            props.fade_alpha = effect.opacity * (1 - progress * effect_config.NOTE_OPACITY_PROGRESS_DECAY)
            props.inner_size = int(props.current_size * effect_config.NOTE_INNER_RATIO)
            props.line_width = max(effect_config.NOTE_CIRCLE_WIDTH_BASE, int(volume * effect_config.NOTE_CIRCLE_WIDTH_SCALE))
            props.should_show_text = progress < render_config.TEXT_PROGRESS_THRESHOLD
            if props.should_show_text:
                props.text_label = EffectRenderer._get_note_text_label(effect)
                if props.text_label:
                    props.text_position = (
                        effect.position[0] - render_config.TEXT_OFFSET_X,
                        effect.position[1] - props.current_size - render_config.TEXT_OFFSET_Y
                    )

        elif effect.effect_type == 'ripple':
            max_size = effect.params.get('max_size', effect_config.RIPPLE_MAX_SIZE_BASE)
            props.current_size = int(max_size * progress)
            props.fade_alpha = effect.opacity * (1 - progress)
            props.line_width = max(effect_config.RIPPLE_THICKNESS_BASE, int((1 - progress) * effect_config.RIPPLE_THICKNESS_SCALE))

        elif effect.effect_type == 'pinch':
            props.current_size = int(effect.size * (1 - progress * effect_config.PINCH_SIZE_PROGRESS_DECAY))
            props.inner_size = int(props.current_size * effect_config.PINCH_INNER_RATIO)

        elif effect.effect_type == 'building_highlight':
            confidence = effect.params.get('confidence', 0.5)
            props.bounding_box = effect.params.get('bounding_box', (0, 0, 100, 100))
            props.corners = EffectRenderer._get_building_corners(props.bounding_box)
            props.pulse_size = GeometryCache.calculate_pulse_size(
                progress,
                effect_config.BUILDING_PULSE_AMPLITUDE,
                effect_config.BUILDING_PULSE_FREQUENCY
            )
            props.border_width = max(effect_config.BUILDING_BORDER_WIDTH_BASE, int(confidence * effect_config.BUILDING_BORDER_WIDTH_SCALE))
            props.corner_size = int(effect_config.BUILDING_CORNER_SIZE_BASE + confidence * effect_config.BUILDING_CORNER_SIZE_SCALE)
            props.text_label = EffectRenderer._get_building_text_label(effect)
            if props.text_label:
                props.text_position = (
                    props.bounding_box[0],
                    props.bounding_box[1] - effect_config.BUILDING_TEXT_OFFSET_Y
                )

        return props

    @staticmethod
    def render_pluck(
        overlay: np.ndarray,
        effect: VisualEffect,
        props: EffectRenderProps
    ) -> np.ndarray:
        x, y = effect.position
        direction = effect.params.get('direction', 'none')

        if direction in ['up', 'down']:
            sign = 1 if direction == 'down' else -1
            end_y = y + sign * props.line_length
            cv2.line(overlay, (x, y), (x, end_y), effect.color, props.line_width)
        else:
            sign = 1 if direction == 'right' else -1
            end_x = x + sign * props.line_length
            cv2.line(overlay, (x, y), (end_x, y), effect.color, props.line_width)

        cv2.circle(overlay, (x, y), props.current_size, effect.color, props.circle_width)
        return overlay

    @staticmethod
    def render_note(
        overlay: np.ndarray,
        effect: VisualEffect,
        props: EffectRenderProps,
        render_config: RenderConfig
    ) -> np.ndarray:
        x, y = effect.position

        cv2.circle(overlay, (x, y), props.current_size, effect.color, props.line_width)
        cv2.circle(overlay, (x, y), props.inner_size, effect.color, -1)

        if props.should_show_text and props.text_label:
            cv2.putText(
                overlay,
                props.text_label,
                props.text_position,
                render_config.FONT_FAMILY,
                render_config.FONT_SCALE_SMALL,
                effect.color,
                render_config.LINE_THICKNESS_DEFAULT
            )
        return overlay

    @staticmethod
    def render_ripple(
        overlay: np.ndarray,
        effect: VisualEffect,
        props: EffectRenderProps
    ) -> np.ndarray:
        cv2.circle(
            overlay,
            effect.position,
            props.current_size,
            effect.color,
            props.line_width
        )
        return overlay

    @staticmethod
    def render_pinch(
        overlay: np.ndarray,
        effect: VisualEffect,
        props: EffectRenderProps,
        effect_config: EffectConfig
    ) -> np.ndarray:
        x, y = effect.position

        cv2.circle(overlay, (x, y), props.current_size, effect.color, effect_config.PINCH_OUTER_WIDTH)
        cv2.circle(overlay, (x, y), props.inner_size, effect.color, effect_config.PINCH_INNER_FILLED)
        return overlay

    @staticmethod
    def render_building_highlight(
        overlay: np.ndarray,
        effect: VisualEffect,
        props: EffectRenderProps,
        effect_config: EffectConfig,
        render_config: RenderConfig
    ) -> np.ndarray:
        x1, y1, x2, y2 = props.bounding_box

        cv2.rectangle(
            overlay,
            (x1 - props.pulse_size, y1 - props.pulse_size),
            (x2 + props.pulse_size, y2 + props.pulse_size),
            effect.color,
            props.border_width
        )

        for cx, cy in props.corners:
            cv2.circle(overlay, (cx, cy), props.corner_size, effect.color, -1)

        if props.text_label:
            cv2.putText(
                overlay,
                props.text_label,
                props.text_position,
                render_config.FONT_FAMILY,
                render_config.FONT_SCALE_MEDIUM,
                effect.color,
                render_config.LINE_THICKNESS_DEFAULT
            )
        return overlay

    @staticmethod
    def render_waveform(
        overlay: np.ndarray,
        effect: VisualEffect,
        progress: float,
        effect_config: EffectConfig
    ) -> np.ndarray:
        x, y = effect.position
        direction = effect.params.get('direction', (1, 0))
        dx, dy = direction
        length = int(effect.size * progress)

        points_tuple = GeometryCache.calculate_waveform_points(
            start_x=x,
            start_y=y,
            dx=float(dx),
            dy=float(dy),
            length=float(length),
            progress=round(progress, 3),
            num_points=effect_config.WAVEFORM_NUM_POINTS,
            amplitude=effect_config.WAVEFORM_AMPLITUDE,
            frequency=effect_config.WAVEFORM_FREQUENCY,
            phase_scale=effect_config.WAVEFORM_PHASE_SCALE
        )

        if len(points_tuple) >= 2:
            points_array = np.array(points_tuple, np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [points_array], False, effect.color, effect_config.WAVEFORM_LINE_WIDTH)
        return overlay

    @staticmethod
    def _get_note_text_label(effect: VisualEffect) -> str:
        note_name = effect.params.get('note_name', '')
        frequency = effect.params.get('frequency', 0)
        if note_name:
            return f"{note_name} ({int(frequency)}Hz)"
        return ""

    @staticmethod
    def _get_building_text_label(effect: VisualEffect) -> str:
        landmark_name = effect.params.get('landmark_name', '')
        confidence = effect.params.get('confidence', 0.5)
        if landmark_name:
            return f"{landmark_name} ({confidence:.1%})"
        return ""

    @staticmethod
    def _get_building_corners(bbox: Tuple[int, int, int, int]) -> List[Tuple[int, int]]:
        x1, y1, x2, y2 = bbox
        return [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]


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
        config: Optional[SystemConfig] = None
    ):
        self.width = width
        self.height = height
        self.config = config or SystemConfig.create_default()

        self.active_effects: deque = deque()
        self.effect_history: deque = deque(maxlen=self.config.render.EFFECT_HISTORY_MAXLEN)

    def trigger_pluck_effect(
        self,
        position: Tuple[int, int],
        direction: str,
        velocity: float,
        color: Optional[Tuple[int, int, int]] = None
    ):
        effect_key = f'pluck_{direction}'
        default_color = getattr(self.config.color, effect_key.upper(), self.config.color.PLUCK)
        effect_color = color or default_color

        effect = VisualEffect(
            effect_type='pluck',
            position=position,
            size=self.config.effect.PLUCK_BASE_SIZE + velocity * self.config.effect.PLUCK_VELOCITY_SIZE_SCALE,
            color=effect_color,
            opacity=self.config.effect.PLUCK_BASE_OPACITY + velocity * self.config.effect.PLUCK_VELOCITY_OPACITY_SCALE,
            duration=self.config.effect.PLUCK_BASE_DURATION + velocity * self.config.effect.PLUCK_VELOCITY_DURATION_SCALE,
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
        base_color = landmark_color or self.config.color.NOTE

        effect = VisualEffect(
            effect_type='note',
            position=position,
            size=self.config.effect.NOTE_BASE_SIZE + volume * self.config.effect.NOTE_VOLUME_SIZE_SCALE,
            color=base_color,
            opacity=self.config.effect.NOTE_BASE_OPACITY + volume * self.config.effect.NOTE_VOLUME_OPACITY_SCALE,
            duration=self.config.effect.NOTE_BASE_DURATION + volume * self.config.effect.NOTE_VOLUME_DURATION_SCALE,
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
        for i in range(self.config.effect.RIPPLE_WAVE_COUNT):
            effect = VisualEffect(
                effect_type='ripple',
                position=position,
                size=self.config.effect.RIPPLE_BASE_SIZE,
                color=color,
                opacity=self.config.effect.RIPPLE_BASE_OPACITY - i * self.config.effect.RIPPLE_OPACITY_DECREMENT,
                duration=self.config.effect.RIPPLE_BASE_DURATION + i * self.config.effect.RIPPLE_DURATION_INCREMENT,
                start_time=time.time() + i * self.config.effect.RIPPLE_START_DELAY,
                params={
                    'max_size': self.config.effect.RIPPLE_MAX_SIZE_BASE + volume * self.config.effect.RIPPLE_MAX_SIZE_VOLUME_SCALE,
                    'wave_idx': i
                }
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
            size=self.config.effect.PINCH_BASE_SIZE + strength * self.config.effect.PINCH_STRENGTH_SIZE_SCALE,
            color=self.config.color.PINCH,
            opacity=self.config.effect.PINCH_BASE_OPACITY + strength * self.config.effect.PINCH_STRENGTH_OPACITY_SCALE,
            duration=self.config.effect.PINCH_DURATION,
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
            opacity=self.config.effect.BUILDING_BASE_OPACITY + confidence * self.config.effect.BUILDING_CONFIDENCE_OPACITY_SCALE,
            duration=self.config.effect.BUILDING_DURATION,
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
            opacity=self.config.effect.WAVEFORM_BASE_OPACITY,
            duration=self.config.effect.WAVEFORM_DURATION,
            start_time=time.time(),
            params={'direction': direction}
        )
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
                props = EffectRenderer.calculate_props(effect, progress, self.config)
                EffectRenderer.render_pluck(overlay, effect, props)

            elif effect.effect_type == 'note':
                props = EffectRenderer.calculate_props(effect, progress, self.config)
                EffectRenderer.render_note(overlay, effect, props, self.config.render)

            elif effect.effect_type == 'ripple':
                props = EffectRenderer.calculate_props(effect, progress, self.config)
                EffectRenderer.render_ripple(overlay, effect, props)

            elif effect.effect_type == 'pinch':
                props = EffectRenderer.calculate_props(effect, progress, self.config)
                EffectRenderer.render_pinch(overlay, effect, props, self.config.effect)

            elif effect.effect_type == 'building_highlight':
                props = EffectRenderer.calculate_props(effect, progress, self.config)
                EffectRenderer.render_building_highlight(
                    overlay, effect, props,
                    self.config.effect, self.config.render
                )

            elif effect.effect_type == 'waveform':
                EffectRenderer.render_waveform(overlay, effect, progress, self.config.effect)

        for idx in reversed(to_remove):
            if idx < len(self.active_effects):
                del self.active_effects[idx]

        cv2.addWeighted(
            overlay, self.config.render.OVERLAY_ALPHA,
            img, 1 - self.config.render.OVERLAY_ALPHA,
            0, img
        )
        return img

    def clear_effects(self):
        self.active_effects.clear()
        GeometryCache.calculate_waveform_points.cache_clear()
        GeometryCache.calculate_pulse_size.cache_clear()


class GestureInteractionEngine:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        config: Optional[SystemConfig] = None,
        gesture_config: Optional[GestureConfig] = None,
        render_config: Optional[RenderConfig] = None,
        effect_config: Optional[EffectConfig] = None,
        color_config: Optional[ColorConfig] = None
    ):
        self.width = width
        self.height = height

        if config is None:
            config = SystemConfig.create_default()
            if gesture_config:
                config = SystemConfig(
                    gesture=gesture_config,
                    render=config.render,
                    effect=config.effect,
                    color=config.color
                )
            if render_config:
                config = SystemConfig(
                    gesture=config.gesture,
                    render=render_config,
                    effect=config.effect,
                    color=config.color
                )
            if effect_config:
                config = SystemConfig(
                    gesture=config.gesture,
                    render=config.render,
                    effect=effect_config,
                    color=config.color
                )
            if color_config:
                config = SystemConfig(
                    gesture=config.gesture,
                    render=config.render,
                    effect=config.effect,
                    color=color_config
                )

        self.config = config

        self.pick_detector = VirtualPickDetector(config=self.config.gesture)
        self.effects_renderer = AREffectsRenderer(width, height, config=self.config)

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

            if left_state.pinch_strength > self.config.gesture.PINCH_VOLUME_THRESHOLD:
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
