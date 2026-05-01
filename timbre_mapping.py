import numpy as np
from typing import Dict, Tuple, Optional, List, Any, Callable
from dataclasses import dataclass, field
import math
from collections import deque
import copy


@dataclass
class AudioParameters:
    base_frequency: float = 55.0
    
    harmonic_count: int = 8
    harmonic_decay: float = 0.7
    harmonic_brightness: float = 0.5
    
    attack_time: float = 0.01
    decay_time: float = 0.2
    sustain_level: float = 0.7
    release_time: float = 0.5
    
    filter_cutoff: float = 2000.0
    filter_resonance: float = 0.3
    filter_type: str = 'lowpass'
    
    distortion_amount: float = 0.0
    reverb_amount: float = 0.3
    delay_amount: float = 0.0
    delay_time: float = 0.25
    
    wave_type: str = 'sawtooth'
    sub_osc_amount: float = 0.3
    noise_amount: float = 0.1
    
    modulation_rate: float = 0.5
    modulation_depth: float = 0.0
    
    landmark_name: str = 'None'
    sound_preset: str = 'default'


@dataclass
class SynthesisPreset:
    name: str
    description: str
    
    base_wave: str
    harmonic_profile: Tuple[float, float, float]
    
    envelope_profile: Tuple[float, float, float, float]
    
    filter_profile: Tuple[float, float, str]
    
    effect_profile: Tuple[float, float, float, float]
    
    modulation_profile: Tuple[float, float]
    
    color: Tuple[int, int, int]


SYNTHESIS_PRESETS = {
    'factory_beat': SynthesisPreset(
        name='factory_beat',
        description='工厂节拍 - 重型工业打击乐',
        base_wave='square',
        harmonic_profile=(12, 0.5, 0.8),
        envelope_profile=(0.005, 0.1, 0.9, 0.3),
        filter_profile=(1500.0, 0.4, 'lowpass'),
        effect_profile=(0.5, 0.2, 0.1, 0.15),
        modulation_profile=(2.0, 0.1),
        color=(80, 80, 100)
    ),
    
    'cinema_ambient': SynthesisPreset(
        name='cinema_ambient',
        description='电影院氛围 - 怀旧电影质感',
        base_wave='triangle',
        harmonic_profile=(6, 0.85, 0.4),
        envelope_profile=(0.1, 0.3, 0.8, 0.8),
        filter_profile=(800.0, 0.2, 'lowpass'),
        effect_profile=(0.0, 0.6, 0.3, 0.3),
        modulation_profile=(0.3, 0.05),
        color=(120, 100, 80)
    ),
    
    'palace_resonance': SynthesisPreset(
        name='palace_resonance',
        description='宫殿共鸣 - 宏伟管风琴音色',
        base_wave='sawtooth',
        harmonic_profile=(16, 0.6, 0.9),
        envelope_profile=(0.05, 0.5, 0.95, 1.5),
        filter_profile=(3000.0, 0.3, 'bandpass'),
        effect_profile=(0.1, 0.8, 0.0, 0.0),
        modulation_profile=(0.8, 0.02),
        color=(180, 140, 80)
    ),
    
    'government_organ': SynthesisPreset(
        name='government_organ',
        description='政府机关 - 庄严管风琴',
        base_wave='sawtooth',
        harmonic_profile=(10, 0.7, 0.7),
        envelope_profile=(0.08, 0.4, 0.85, 1.0),
        filter_profile=(2000.0, 0.25, 'lowpass'),
        effect_profile=(0.2, 0.5, 0.0, 0.0),
        modulation_profile=(0.5, 0.03),
        color=(100, 90, 110)
    ),
    
    'station_industrial': SynthesisPreset(
        name='station_industrial',
        description='车站工业 - 机械节奏',
        base_wave='pulse',
        harmonic_profile=(8, 0.6, 0.6),
        envelope_profile=(0.003, 0.15, 0.7, 0.4),
        filter_profile=(4000.0, 0.5, 'highpass'),
        effect_profile=(0.4, 0.3, 0.2, 0.2),
        modulation_profile=(4.0, 0.15),
        color=(140, 130, 120)
    ),
    
    'cinema_dramatic': SynthesisPreset(
        name='cinema_dramatic',
        description='戏剧电影 - 戏剧性电影音效',
        base_wave='sawtooth',
        harmonic_profile=(12, 0.65, 0.85),
        envelope_profile=(0.02, 0.2, 0.8, 0.6),
        filter_profile=(2500.0, 0.35, 'lowpass'),
        effect_profile=(0.3, 0.4, 0.15, 0.2),
        modulation_profile=(1.5, 0.08),
        color=(160, 60, 60)
    ),
    
    'default': SynthesisPreset(
        name='default',
        description='默认预设',
        base_wave='sawtooth',
        harmonic_profile=(8, 0.7, 0.6),
        envelope_profile=(0.02, 0.2, 0.7, 0.5),
        filter_profile=(2000.0, 0.3, 'lowpass'),
        effect_profile=(0.1, 0.3, 0.0, 0.0),
        modulation_profile=(0.5, 0.0),
        color=(100, 100, 100)
    ),
}


class BuildingFeatureMapper:
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        
        self._wave_functions: Dict[str, Callable] = {
            'sine': self._generate_sine,
            'square': self._generate_square,
            'sawtooth': self._generate_sawtooth,
            'triangle': self._generate_triangle,
            'pulse': self._generate_pulse,
        }
        
        self._filter_types: Dict[str, Callable] = {
            'lowpass': self._lowpass_filter,
            'highpass': self._highpass_filter,
            'bandpass': self._bandpass_filter,
        }
    
    def map_features_to_parameters(
        self,
        building_features: Dict[str, Any]
    ) -> AudioParameters:
        params = AudioParameters()
        
        preset_name = building_features.get('sound_preset', 'default')
        preset = SYNTHESIS_PRESETS.get(preset_name, SYNTHESIS_PRESETS['default'])
        
        params.base_frequency = building_features.get('base_frequency', 55.0)
        params.sound_preset = preset_name
        params.landmark_name = building_features.get('landmark_name', 'Unknown')
        
        glass_ratio = building_features.get('glass_ratio', 0.2)
        steel_density = building_features.get('steel_density', 0.5)
        brick_ratio = building_features.get('brick_ratio', 0.4)
        concrete_ratio = building_features.get('concrete_ratio', 0.6)
        harmonic_complexity = building_features.get('harmonic_complexity', 0.7)
        
        base_harmonic_count, base_harmonic_decay, base_harmonic_brightness = preset.harmonic_profile
        
        params.harmonic_count = int(
            base_harmonic_count * (0.7 + 0.6 * steel_density)
        )
        params.harmonic_count = max(4, min(24, params.harmonic_count))
        
        params.harmonic_decay = base_harmonic_decay * (0.8 + 0.4 * concrete_ratio)
        params.harmonic_decay = max(0.3, min(0.95, params.harmonic_decay))
        
        params.harmonic_brightness = base_harmonic_brightness * (0.5 + glass_ratio)
        params.harmonic_brightness = max(0.2, min(1.0, params.harmonic_brightness))
        
        params.harmonic_brightness += (harmonic_complexity - 0.5) * 0.3
        params.harmonic_brightness = max(0.2, min(1.0, params.harmonic_brightness))
        
        base_attack, base_decay, base_sustain, base_release = preset.envelope_profile
        
        params.attack_time = base_attack * (1.0 - 0.5 * steel_density)
        params.attack_time = max(0.001, min(0.5, params.attack_time))
        
        params.decay_time = base_decay * (0.8 + 0.4 * concrete_ratio)
        params.decay_time = max(0.05, min(2.0, params.decay_time))
        
        params.sustain_level = base_sustain * (0.7 + 0.6 * brick_ratio)
        params.sustain_level = max(0.3, min(1.0, params.sustain_level))
        
        params.release_time = base_release * (0.7 + 0.6 * glass_ratio)
        params.release_time = max(0.1, min(3.0, params.release_time))
        
        base_cutoff, base_resonance, filter_type = preset.filter_profile
        
        params.filter_cutoff = base_cutoff * (0.5 + glass_ratio)
        params.filter_cutoff = max(100.0, min(8000.0, params.filter_cutoff))
        
        params.filter_resonance = base_resonance * (0.7 + 0.6 * steel_density)
        params.filter_resonance = max(0.0, min(0.9, params.filter_resonance))
        
        params.filter_type = filter_type
        
        base_distortion, base_reverb, base_delay, base_delay_time = preset.effect_profile
        
        params.distortion_amount = base_distortion * (0.5 + steel_density)
        params.distortion_amount = max(0.0, min(1.0, params.distortion_amount))
        
        params.reverb_amount = base_reverb * (0.6 + 0.8 * glass_ratio)
        params.reverb_amount = max(0.0, min(1.0, params.reverb_amount))
        
        params.delay_amount = base_delay * (0.5 + 0.5 * brick_ratio)
        params.delay_amount = max(0.0, min(0.8, params.delay_amount))
        
        params.delay_time = base_delay_time
        params.delay_time = max(0.05, min(0.5, params.delay_time))
        
        params.wave_type = preset.base_wave
        
        params.sub_osc_amount = 0.2 + 0.4 * concrete_ratio
        params.sub_osc_amount = max(0.0, min(0.6, params.sub_osc_amount))
        
        params.noise_amount = 0.05 + 0.2 * steel_density
        params.noise_amount = max(0.0, min(0.5, params.noise_amount))
        
        base_mod_rate, base_mod_depth = preset.modulation_profile
        
        params.modulation_rate = base_mod_rate * (0.8 + 0.4 * glass_ratio)
        params.modulation_rate = max(0.1, min(10.0, params.modulation_rate))
        
        params.modulation_depth = base_mod_depth * (0.5 + steel_density)
        params.modulation_depth = max(0.0, min(0.5, params.modulation_depth))
        
        return params
    
    def generate_waveform(
        self,
        params: AudioParameters,
        duration: float = 1.0,
        velocity: float = 1.0
    ) -> np.ndarray:
        num_samples = int(duration * self.sample_rate)
        t = np.linspace(0, duration, num_samples, endpoint=False)
        
        wave_func = self._wave_functions.get(params.wave_type, self._generate_sawtooth)
        
        main_wave = np.zeros(num_samples, dtype=np.float64)
        
        harmonic_count = params.harmonic_count
        brightness_factor = params.harmonic_brightness
        
        for i in range(1, harmonic_count + 1):
            harmonic_freq = params.base_frequency * i
            
            decay = params.harmonic_decay ** (i - 1)
            harmonic_brightness = 1.0 + (brightness_factor - 0.5) * (i / harmonic_count)
            
            amplitude = (1.0 / i) * decay * harmonic_brightness * velocity
            
            phase = np.random.rand() * 2 * np.pi
            
            harmonic = amplitude * wave_func(t, harmonic_freq, phase)
            main_wave += harmonic
        
        if params.sub_osc_amount > 0:
            sub_freq = params.base_frequency / 2.0
            sub_wave = params.sub_osc_amount * velocity * self._generate_square(t, sub_freq, 0)
            main_wave += sub_wave
        
        if params.noise_amount > 0:
            noise = params.noise_amount * velocity * np.random.randn(num_samples)
            main_wave += noise
        
        envelope = self._generate_envelope(params, num_samples, duration)
        main_wave = main_wave * envelope
        
        if params.filter_cutoff > 0:
            filter_func = self._filter_types.get(
                params.filter_type, 
                self._lowpass_filter
            )
            main_wave = filter_func(
                main_wave, 
                params.filter_cutoff,
                params.filter_resonance
            )
        
        main_wave = self._normalize_wave(main_wave)
        
        return main_wave.astype(np.float32)
    
    def _generate_envelope(
        self,
        params: AudioParameters,
        num_samples: int,
        duration: float
    ) -> np.ndarray:
        t = np.linspace(0, duration, num_samples, endpoint=False)
        
        attack_samples = int(params.attack_time * self.sample_rate)
        decay_samples = int(params.decay_time * self.sample_rate)
        release_samples = int(params.release_time * self.sample_rate)
        
        envelope = np.ones(num_samples, dtype=np.float64)
        
        if attack_samples > 0:
            attack_slice = slice(0, min(attack_samples, num_samples))
            envelope[attack_slice] = np.linspace(
                0, 1.0, 
                min(attack_samples, num_samples)
            )
        
        if decay_samples > 0:
            decay_start = attack_samples
            decay_end = min(attack_samples + decay_samples, num_samples)
            
            if decay_start < decay_end:
                decay_length = decay_end - decay_start
                decay_slice = slice(decay_start, decay_end)
                envelope[decay_slice] = np.linspace(
                    1.0, params.sustain_level,
                    decay_length
                )
        
        if release_samples > 0:
            release_start = max(0, num_samples - release_samples)
            release_slice = slice(release_start, num_samples)
            release_length = num_samples - release_start
            
            envelope[release_slice] *= np.linspace(1.0, 0.0, release_length)
        
        return envelope
    
    def _generate_sine(
        self,
        t: np.ndarray,
        frequency: float,
        phase: float = 0.0
    ) -> np.ndarray:
        return np.sin(2 * np.pi * frequency * t + phase)
    
    def _generate_square(
        self,
        t: np.ndarray,
        frequency: float,
        phase: float = 0.0
    ) -> np.ndarray:
        return np.sign(np.sin(2 * np.pi * frequency * t + phase))
    
    def _generate_sawtooth(
        self,
        t: np.ndarray,
        frequency: float,
        phase: float = 0.0
    ) -> np.ndarray:
        period = 1.0 / frequency
        normalized = (t * frequency + phase / (2 * np.pi)) % 1.0
        return 2.0 * normalized - 1.0
    
    def _generate_triangle(
        self,
        t: np.ndarray,
        frequency: float,
        phase: float = 0.0
    ) -> np.ndarray:
        period = 1.0 / frequency
        normalized = (t * frequency + phase / (2 * np.pi)) % 1.0
        return 4.0 * np.abs(normalized - 0.5) - 1.0
    
    def _generate_pulse(
        self,
        t: np.ndarray,
        frequency: float,
        phase: float = 0.0
    ) -> np.ndarray:
        period = 1.0 / frequency
        normalized = (t * frequency + phase / (2 * np.pi)) % 1.0
        return np.where(normalized < 0.2, 1.0, -1.0)
    
    def _lowpass_filter(
        self,
        wave: np.ndarray,
        cutoff: float,
        resonance: float = 0.0
    ) -> np.ndarray:
        dt = 1.0 / self.sample_rate
        rc = 1.0 / (2 * np.pi * cutoff)
        alpha = dt / (rc + dt)
        
        filtered = np.zeros_like(wave)
        filtered[0] = wave[0]
        
        for i in range(1, len(wave)):
            filtered[i] = filtered[i-1] + alpha * (wave[i] - filtered[i-1])
        
        if resonance > 0:
            feedback = np.zeros_like(wave)
            for i in range(2, len(filtered)):
                feedback[i] = filtered[i] + resonance * (filtered[i] - filtered[i-2])
            filtered = feedback
        
        return filtered
    
    def _highpass_filter(
        self,
        wave: np.ndarray,
        cutoff: float,
        resonance: float = 0.0
    ) -> np.ndarray:
        dt = 1.0 / self.sample_rate
        rc = 1.0 / (2 * np.pi * cutoff)
        alpha = rc / (rc + dt)
        
        filtered = np.zeros_like(wave)
        filtered[0] = wave[0]
        
        for i in range(1, len(wave)):
            filtered[i] = alpha * (filtered[i-1] + wave[i] - wave[i-1])
        
        return filtered
    
    def _bandpass_filter(
        self,
        wave: np.ndarray,
        cutoff: float,
        resonance: float = 0.0
    ) -> np.ndarray:
        low_passed = self._lowpass_filter(wave, cutoff * 1.5, resonance)
        band_passed = self._highpass_filter(low_passed, cutoff * 0.5, resonance)
        return band_passed
    
    def _normalize_wave(self, wave: np.ndarray) -> np.ndarray:
        max_amp = np.max(np.abs(wave))
        
        if max_amp > 0:
            return wave / max_amp * 0.9
        else:
            return wave


class IndustrialSoundEngine:
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.mapper = BuildingFeatureMapper(sample_rate)
        
        self.current_parameters: Optional[AudioParameters] = None
        self.current_features: Optional[Dict[str, Any]] = None
        
        self.parameter_history: deque = deque(maxlen=10)
        self.sound_cache: Dict[str, np.ndarray] = {}
        
        self._effects_buffer: Dict[str, np.ndarray] = {}
    
    def update_building_features(
        self,
        building_features: Dict[str, Any]
    ) -> AudioParameters:
        self.current_features = building_features
        
        self.current_parameters = self.mapper.map_features_to_parameters(building_features)
        
        self.parameter_history.append(copy.deepcopy(self.current_parameters))
        
        return self.current_parameters
    
    def get_current_parameters(self) -> Optional[AudioParameters]:
        return self.current_parameters
    
    def generate_industrial_sound(
        self,
        duration: float = 1.0,
        velocity: float = 1.0,
        pitch_offset: float = 0.0
    ) -> Tuple[np.ndarray, Optional[AudioParameters]]:
        if self.current_parameters is None:
            empty = np.zeros(int(duration * self.sample_rate), dtype=np.float32)
            return empty, None
        
        params = copy.deepcopy(self.current_parameters)
        
        if pitch_offset != 0:
            params.base_frequency = params.base_frequency * (2 ** (pitch_offset / 12.0))
        
        cache_key = f"{params.base_frequency:.1f}_{duration:.2f}_{velocity:.2f}"
        
        if cache_key in self.sound_cache:
            return self.sound_cache[cache_key].copy(), params
        
        wave = self.mapper.generate_waveform(params, duration, velocity)
        
        if params.reverb_amount > 0:
            wave = self._apply_reverb(wave, params.reverb_amount)
        
        if params.delay_amount > 0:
            wave = self._apply_delay(wave, params.delay_amount, params.delay_time)
        
        if params.distortion_amount > 0:
            wave = self._apply_distortion(wave, params.distortion_amount)
        
        wave = self._normalize_wave(wave)
        
        if len(self.sound_cache) > 100:
            self.sound_cache.clear()
        
        self.sound_cache[cache_key] = wave.copy()
        
        return wave, params
    
    def _apply_reverb(
        self,
        wave: np.ndarray,
        amount: float
    ) -> np.ndarray:
        if amount <= 0:
            return wave
        
        reverb_wave = np.zeros_like(wave)
        
        delay_times = [0.03, 0.05, 0.07, 0.09]
        gains = [0.6, 0.45, 0.3, 0.2]
        
        for delay, gain in zip(delay_times, gains):
            delay_samples = int(delay * self.sample_rate)
            if delay_samples < len(wave):
                reverb_wave[delay_samples:] += wave[:-delay_samples] * gain
        
        reverb_wave = reverb_wave * amount
        
        return wave + reverb_wave
    
    def _apply_delay(
        self,
        wave: np.ndarray,
        amount: float,
        delay_time: float
    ) -> np.ndarray:
        if amount <= 0:
            return wave
        
        delay_wave = np.zeros_like(wave)
        delay_samples = int(delay_time * self.sample_rate)
        
        if delay_samples < len(wave):
            delay_wave[delay_samples:] = wave[:-delay_samples] * amount
            
            for _ in range(2):
                if delay_samples * 2 < len(wave):
                    delay_wave[delay_samples * 2:] += delay_wave[delay_samples:-delay_samples] * 0.5
        
        return wave + delay_wave
    
    def _apply_distortion(
        self,
        wave: np.ndarray,
        amount: float
    ) -> np.ndarray:
        if amount <= 0:
            return wave
        
        drive = 1.0 + amount * 4.0
        
        distorted = np.tanh(wave * drive) / np.tanh(drive)
        
        mix = (1.0 - amount) * wave + amount * distorted
        
        return mix
    
    def _normalize_wave(self, wave: np.ndarray) -> np.ndarray:
        max_amp = np.max(np.abs(wave))
        
        if max_amp > 0:
            return wave / max_amp * 0.95
        else:
            return wave
    
    def get_parameters_summary(self) -> Dict[str, Any]:
        if self.current_parameters is None:
            return {}
        
        p = self.current_parameters
        
        return {
            'landmark': p.landmark_name,
            'preset': p.sound_preset,
            'base_freq': p.base_frequency,
            'harmonics': p.harmonic_count,
            'attack': p.attack_time,
            'decay': p.decay_time,
            'sustain': p.sustain_level,
            'release': p.release_time,
            'filter_cutoff': p.filter_cutoff,
            'distortion': p.distortion_amount,
            'reverb': p.reverb_amount,
            'delay': p.delay_amount,
        }
