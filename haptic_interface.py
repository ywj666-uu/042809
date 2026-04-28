import numpy as np
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass
import time
from collections import deque
import threading


@dataclass
class HapticFeedbackEvent:
    finger_index: int
    intensity: float
    duration: float
    frequency: float
    waveform: str
    timestamp: float


@dataclass
class FingerState:
    finger_index: int
    is_playing: bool
    vibration_intensity: float
    string_tension: float
    last_play_time: float


class HapticGloveInterface:
    def __init__(self, num_fingers: int = 5):
        self.num_fingers = num_fingers
        
        self.is_connected = False
        self.is_simulated = True
        
        self.finger_states: Dict[int, FingerState] = {}
        for i in range(num_fingers):
            self.finger_states[i] = FingerState(
                finger_index=i,
                is_playing=False,
                vibration_intensity=0.0,
                string_tension=0.5,
                last_play_time=0.0
            )
        
        self.event_history: deque = deque(maxlen=100)
        
        self.string_tension_profiles = {
            1: 1.0,
            2: 0.9,
            3: 0.8,
            4: 0.7,
            5: 0.6,
            6: 0.5
        }
        
        self.waveform_types = {
            'sine': self._sine_wave,
            'square': self._square_wave,
            'triangle': self._triangle_wave,
            'sawtooth': self._sawtooth_wave,
            'pluck': self._pluck_wave
        }
        
        self.is_running = False
        self.haptic_thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        
        self.vibration_buffer = np.zeros((num_fingers, 1000), dtype=np.float32)
        self.buffer_index = 0
        
    def connect(self, simulate: bool = True) -> bool:
        self.is_simulated = simulate
        
        if simulate:
            self.is_connected = True
            self.is_running = True
            print("[触觉反馈] 模拟模式已连接")
        else:
            self._connect_real_glove()
        
        return self.is_connected
    
    def _connect_real_glove(self) -> bool:
        print("[触觉反馈] 正在连接触觉反馈手套...")
        print("[触觉反馈] 警告: 实际硬件连接需要额外驱动和SDK")
        print("[触觉反馈] 请确保已安装:")
        print("  - 触觉反馈手套驱动程序")
        print("  - 电刺激模块SDK")
        print("  - 蓝牙或USB连接")
        print("[触觉反馈] 切换到模拟模式")
        
        self.is_simulated = True
        self.is_connected = True
        self.is_running = True
        return True
    
    def disconnect(self):
        self.is_running = False
        if self.haptic_thread and self.haptic_thread.is_alive():
            self.haptic_thread.join()
        self.is_connected = False
        print("[触觉反馈] 已断开连接")
    
    def trigger_pluck_feedback(
        self,
        finger_index: int,
        string_index: int,
        velocity: float,
        frequency: float
    ) -> Optional[HapticFeedbackEvent]:
        if not self.is_connected:
            return None
        
        intensity = self._calculate_intensity(velocity, string_index)
        duration = self._calculate_duration(frequency, string_index)
        freq = self._calculate_vibration_frequency(frequency)
        
        event = HapticFeedbackEvent(
            finger_index=finger_index,
            intensity=intensity,
            duration=duration,
            frequency=freq,
            waveform='pluck',
            timestamp=time.time()
        )
        
        with self.lock:
            self.event_history.append(event)
            
            self.finger_states[finger_index].is_playing = True
            self.finger_states[finger_index].vibration_intensity = intensity
            self.finger_states[finger_index].string_tension = self.string_tension_profiles.get(
                string_index + 1, 0.5
            )
            self.finger_states[finger_index].last_play_time = time.time()
        
        if self.is_simulated:
            self._simulate_feedback(event)
        else:
            self._send_to_glove(event)
        
        return event
    
    def _calculate_intensity(self, velocity: float, string_index: int) -> float:
        normalized_velocity = np.clip(velocity / 200.0, 0.0, 1.0)
        
        string_tension = self.string_tension_profiles.get(string_index + 1, 0.5)
        
        intensity = 0.2 + 0.8 * normalized_velocity * string_tension
        
        return np.clip(intensity, 0.0, 1.0)
    
    def _calculate_duration(self, frequency: float, string_index: int) -> float:
        base_duration = 0.3
        
        string_decay_factor = 1.0 - (string_index * 0.08)
        
        duration = base_duration * string_decay_factor
        
        return max(0.1, duration)
    
    def _calculate_vibration_frequency(self, audio_frequency: float) -> float:
        min_vib_freq = 50.0
        max_vib_freq = 300.0
        
        if audio_frequency > 0:
            log_freq = np.log10(audio_frequency)
            normalized = (log_freq - 2.0) / 2.0
            vib_freq = min_vib_freq + normalized * (max_vib_freq - min_vib_freq)
        else:
            vib_freq = 150.0
        
        return np.clip(vib_freq, min_vib_freq, max_vib_freq)
    
    def _simulate_feedback(self, event: HapticFeedbackEvent):
        waveform_func = self.waveform_types.get(event.waveform, self._sine_wave)
        
        num_samples = int(event.duration * 1000)
        t = np.linspace(0, event.duration, num_samples)
        
        waveform = waveform_func(t, event.frequency, event.intensity)
        
        with self.lock:
            if event.finger_index < self.num_fingers:
                start_idx = self.buffer_index
                end_idx = start_idx + num_samples
                if end_idx > 1000:
                    end_idx = 1000
                    actual_samples = end_idx - start_idx
                    self.vibration_buffer[event.finger_index, start_idx:end_idx] = waveform[:actual_samples]
                else:
                    self.vibration_buffer[event.finger_index, start_idx:end_idx] = waveform
        
        print(f"[触觉反馈] 手指{event.finger_index + 1}: 强度={event.intensity:.2f}, 频率={event.frequency:.1f}Hz")
    
    def _send_to_glove(self, event: HapticFeedbackEvent):
        print(f"[触觉反馈] 发送到手套: 手指{event.finger_index + 1}")
    
    def _sine_wave(self, t: np.ndarray, frequency: float, amplitude: float) -> np.ndarray:
        return amplitude * np.sin(2 * np.pi * frequency * t)
    
    def _square_wave(self, t: np.ndarray, frequency: float, amplitude: float) -> np.ndarray:
        return amplitude * np.sign(np.sin(2 * np.pi * frequency * t))
    
    def _triangle_wave(self, t: np.ndarray, frequency: float, amplitude: float) -> np.ndarray:
        period = 1.0 / frequency
        normalized_time = (t % period) / period
        return amplitude * (2 * np.abs(2 * (normalized_time - 0.5)) - 1)
    
    def _sawtooth_wave(self, t: np.ndarray, frequency: float, amplitude: float) -> np.ndarray:
        period = 1.0 / frequency
        normalized_time = (t % period) / period
        return amplitude * (2 * normalized_time - 1)
    
    def _pluck_wave(self, t: np.ndarray, frequency: float, amplitude: float) -> np.ndarray:
        sine_wave = np.sin(2 * np.pi * frequency * t)
        decay = np.exp(-t * 10.0)
        attack = np.clip(t * 20.0, 0.0, 1.0)
        
        return amplitude * sine_wave * decay * attack
    
    def get_finger_state(self, finger_index: int) -> Optional[FingerState]:
        with self.lock:
            return self.finger_states.get(finger_index)
    
    def get_all_states(self) -> Dict[int, FingerState]:
        with self.lock:
            return {k: v for k, v in self.finger_states.items()}
    
    def get_recent_events(self, count: int = 10) -> List[HapticFeedbackEvent]:
        with self.lock:
            events = list(self.event_history)[-count:]
        return events
    
    def update(self):
        current_time = time.time()
        with self.lock:
            for finger_idx, state in self.finger_states.items():
                if state.is_playing:
                    time_since_play = current_time - state.last_play_time
                    if time_since_play > 0.5:
                        state.is_playing = False
                        state.vibration_intensity = 0.0
        
        self.buffer_index = (self.buffer_index + 1) % 1000


class HapticVisualizer:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        
        self.panel_x = int(width * 0.45)
        self.panel_y = int(height * 0.05)
        self.panel_width = int(width * 0.25)
        self.panel_height = int(height * 0.2)
        
        self.finger_colors = [
            (255, 100, 100),
            (255, 180, 100),
            (255, 255, 100),
            (100, 255, 100),
            (100, 180, 255),
        ]
        
        self.finger_names = ['拇指', '食指', '中指', '无名指', '小指']
    
    def render(self, img, glove_interface: HapticGloveInterface) -> np.ndarray:
        import cv2
        
        overlay = img.copy()
        
        states = glove_interface.get_all_states()
        is_connected = glove_interface.is_connected
        is_simulated = glove_interface.is_simulated
        
        cv2.rectangle(
            overlay,
            (self.panel_x, self.panel_y),
            (self.panel_x + self.panel_width, self.panel_y + self.panel_height),
            (30, 30, 30),
            -1
        )
        
        border_color = (0, 255, 100) if is_connected else (150, 150, 150)
        cv2.rectangle(
            overlay,
            (self.panel_x, self.panel_y),
            (self.panel_x + self.panel_width, self.panel_y + self.panel_height),
            border_color,
            2
        )
        
        status_text = "✓ 已连接" if is_connected else "✗ 未连接"
        mode_text = "(模拟模式)" if is_simulated else "(硬件模式)"
        
        cv2.putText(
            overlay,
            f"👋 触觉反馈 {status_text} {mode_text}",
            (self.panel_x + 10, self.panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            border_color,
            1
        )
        
        finger_start_x = self.panel_x + 20
        finger_start_y = self.panel_y + 45
        finger_width = 35
        finger_height = 80
        finger_spacing = 10
        
        for i in range(5):
            fx = finger_start_x + i * (finger_width + finger_spacing)
            fy = finger_start_y
            
            state = states.get(i)
            
            if state and state.is_playing:
                intensity = state.vibration_intensity
                color = self.finger_colors[i]
                
                cv2.rectangle(
                    overlay,
                    (fx, fy),
                    (fx + finger_width, fy + finger_height),
                    color,
                    -1
                )
                
                alpha = 0.5 + 0.5 * intensity
                cv2.rectangle(
                    overlay,
                    (fx, fy),
                    (fx + finger_width, fy + int(finger_height * intensity)),
                    (255, 255, 255),
                    -1
                )
            else:
                cv2.rectangle(
                    overlay,
                    (fx, fy),
                    (fx + finger_width, fy + finger_height),
                    (60, 60, 60),
                    1
                )
            
            cv2.putText(
                overlay,
                self.finger_names[i],
                (fx + 2, fy + finger_height + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (180, 180, 180),
                1
            )
        
        recent_events = glove_interface.get_recent_events(3)
        if recent_events:
            event_text = f"最近: 手指{recent_events[-1].finger_index + 1} "
            event_text += f"强度:{recent_events[-1].intensity:.2f}"
            cv2.putText(
                overlay,
                event_text,
                (self.panel_x + 10, self.panel_y + self.panel_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (150, 200, 255),
                1
            )
        
        alpha = 0.8
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img


class StringTensionSimulator:
    def __init__(self):
        self.string_tensions = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        
        self.pluck_response_params = {
            'attack_time': 0.05,
            'decay_coeff': 15.0,
            'peak_amplitude': 1.0
        }
    
    def calculate_pluck_force(
        self,
        velocity: float,
        string_index: int,
        fret: int = 0
    ) -> float:
        base_force = np.clip(velocity / 100.0, 0.0, 1.0)
        
        tension = self.string_tensions[string_index]
        
        fret_factor = 1.0 - (fret * 0.02)
        fret_factor = max(0.5, fret_factor)
        
        force = base_force * tension * fret_factor
        
        return np.clip(force, 0.0, 1.0)
    
    def generate_vibration_profile(
        self,
        force: float,
        duration: float = 0.5,
        sample_rate: int = 1000
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * sample_rate))
        
        attack = np.clip(t / self.pluck_response_params['attack_time'], 0.0, 1.0)
        
        decay = np.exp(-t * self.pluck_response_params['decay_coeff'])
        
        envelope = attack * decay
        
        vibration = force * self.pluck_response_params['peak_amplitude'] * envelope
        
        return vibration
    
    def get_finger_feedback_intensity(
        self,
        pluck_force: float,
        string_tension: float
    ) -> Dict[str, float]:
        vibration_intensity = pluck_force * 0.8
        string_tension_feedback = string_tension * 0.5
        
        overall_intensity = vibration_intensity + string_tension_feedback
        overall_intensity = np.clip(overall_intensity, 0.0, 1.0)
        
        return {
            'vibration_intensity': vibration_intensity,
            'tension_feedback': string_tension_feedback,
            'overall_intensity': overall_intensity
        }
