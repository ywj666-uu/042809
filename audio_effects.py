import numpy as np
from typing import Dict, Tuple, Optional, List
import warnings

try:
    from scipy import signal
    from scipy.signal import lfilter, butter, convolve
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    warnings.warn("scipy not installed. Some audio effects may be limited.")


class AudioEffectsProcessor:
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self._reverb_buffer = None
        
    def apply_volume_envelope(
        self,
        audio: np.ndarray,
        attack_time: float = 0.01,
        decay_time: float = 0.1,
        sustain_level: float = 0.7,
        release_time: float = 0.3,
        total_duration: Optional[float] = None
    ) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float64)
        num_samples = len(audio)
        
        if total_duration is None:
            total_duration = num_samples / self.sample_rate
        
        attack_samples = int(attack_time * self.sample_rate)
        decay_samples = int(decay_time * self.sample_rate)
        release_samples = int(release_time * self.sample_rate)
        
        sustain_samples = max(0, num_samples - attack_samples - decay_samples - release_samples)
        
        envelope = np.ones(num_samples, dtype=np.float64)
        
        if attack_samples > 0:
            envelope[:attack_samples] = np.linspace(0.0, 1.0, attack_samples)
        
        decay_start = attack_samples
        decay_end = attack_samples + decay_samples
        if decay_samples > 0:
            envelope[decay_start:decay_end] = np.linspace(1.0, sustain_level, decay_samples)
        
        sustain_start = decay_end
        sustain_end = decay_end + sustain_samples
        if sustain_samples > 0:
            envelope[sustain_start:sustain_end] = sustain_level
        
        if release_samples > 0 and sustain_end < num_samples:
            release_values = np.linspace(sustain_level, 0.0, release_samples)
            envelope[sustain_end:sustain_end + len(release_values)] = release_values
        
        if sustain_end + release_samples < num_samples:
            envelope[sustain_end + release_samples:] = 0.0
        
        return audio * envelope
    
    def apply_tremolo(
        self,
        audio: np.ndarray,
        frequency: float = 5.0,
        depth: float = 0.5
    ) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float64)
        num_samples = len(audio)
        
        t = np.linspace(0, num_samples / self.sample_rate, num_samples, endpoint=False)
        
        tremolo_env = 1.0 - depth * 0.5 * (1.0 + np.sin(2 * np.pi * frequency * t))
        
        return audio * tremolo_env
    
    def apply_vibrato(
        self,
        audio: np.ndarray,
        frequency: float = 5.0,
        depth: float = 0.005
    ) -> np.ndarray:
        if not SCIPY_AVAILABLE:
            return audio
        
        audio = np.asarray(audio, dtype=np.float64)
        num_samples = len(audio)
        
        t = np.linspace(0, num_samples / self.sample_rate, num_samples, endpoint=False)
        
        pitch_variation = depth * np.sin(2 * np.pi * frequency * t)
        
        time_stretch = 1.0 + pitch_variation
        
        new_time = np.cumsum(time_stretch) / self.sample_rate
        new_time = new_time - new_time[0]
        
        original_time = np.linspace(0, new_time[-1], num_samples)
        
        interpolator = np.interp(original_time, new_time, audio)
        
        return interpolator
    
    def apply_brightness(
        self,
        audio: np.ndarray,
        brightness: float = 0.5
    ) -> np.ndarray:
        if not SCIPY_AVAILABLE:
            return audio * (0.5 + 0.5 * brightness)
        
        audio = np.asarray(audio, dtype=np.float64)
        
        brightness = np.clip(brightness, 0.0, 1.0)
        
        if brightness < 0.5:
            cutoff = 1000 + 4000 * (brightness * 2)
            nyquist = self.sample_rate / 2
            normal_cutoff = cutoff / nyquist
            
            if normal_cutoff < 1.0:
                b, a = butter(2, normal_cutoff, btype='low', analog=False)
                audio = lfilter(b, a, audio)
        else:
            gain = 1.0 + (brightness - 0.5) * 2.0
            
            nyquist = self.sample_rate / 2
            cutoff_high = 2000 / nyquist
            
            if cutoff_high < 1.0:
                b, a = butter(2, cutoff_high, btype='high', analog=False)
                high_freq = lfilter(b, a, audio)
                audio = audio + (gain - 1.0) * high_freq
        
        return audio
    
    def apply_equalizer(
        self,
        audio: np.ndarray,
        low_gain: float = 1.0,
        mid_gain: float = 1.0,
        high_gain: float = 1.0
    ) -> np.ndarray:
        if not SCIPY_AVAILABLE:
            return audio * (low_gain * 0.3 + mid_gain * 0.4 + high_gain * 0.3)
        
        audio = np.asarray(audio, dtype=np.float64)
        nyquist = self.sample_rate / 2
        
        low_cutoff = 200 / nyquist
        mid_low_cutoff = 200 / nyquist
        mid_high_cutoff = 2000 / nyquist
        high_cutoff = 2000 / nyquist
        
        result = np.zeros_like(audio)
        
        if low_gain != 1.0 and low_cutoff < 1.0:
            b, a = butter(2, low_cutoff, btype='low', analog=False)
            low_band = lfilter(b, a, audio)
            result += low_band * low_gain
        
        if mid_gain != 1.0 and mid_low_cutoff < 1.0 and mid_high_cutoff < 1.0:
            b, a = butter(2, [mid_low_cutoff, mid_high_cutoff], btype='band', analog=False)
            mid_band = lfilter(b, a, audio)
            result += mid_band * mid_gain
        
        if high_gain != 1.0 and high_cutoff < 1.0:
            b, a = butter(2, high_cutoff, btype='high', analog=False)
            high_band = lfilter(b, a, audio)
            result += high_band * high_gain
        
        if low_gain == 1.0 and mid_gain == 1.0 and high_gain == 1.0:
            return audio
        
        if low_gain != 1.0 and mid_gain != 1.0 and high_gain != 1.0:
            pass
        else:
            result += audio * 0.5
        
        return result
    
    def apply_reverb_simple(
        self,
        audio: np.ndarray,
        decay: float = 0.5,
        delay_ms: float = 50.0,
        echo_count: int = 4
    ) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float64)
        
        delay_samples = int(delay_ms * self.sample_rate / 1000)
        
        result = audio.copy()
        
        for i in range(1, echo_count + 1):
            echo_delay = delay_samples * i
            echo_decay = decay ** i
            
            if echo_delay < len(audio):
                echo = np.zeros_like(audio)
                echo[echo_delay:] = audio[:-echo_delay] * echo_decay
                result += echo
        
        max_amp = np.max(np.abs(result))
        if max_amp > 0:
            result = result / max_amp * np.max(np.abs(audio))
        
        return result
    
    def apply_reverb_convolution(
        self,
        audio: np.ndarray,
        room_size: float = 0.5,
        damping: float = 0.5,
        wet_level: float = 0.3
    ) -> np.ndarray:
        if not SCIPY_AVAILABLE:
            return self.apply_reverb_simple(audio, decay=damping)
        
        audio = np.asarray(audio, dtype=np.float64)
        
        room_size = np.clip(room_size, 0.1, 1.0)
        damping = np.clip(damping, 0.1, 0.9)
        wet_level = np.clip(wet_level, 0.0, 1.0)
        
        reverb_length = int(self.sample_rate * room_size * 2.0)
        
        t = np.linspace(0, room_size * 2.0, reverb_length, endpoint=False)
        
        decay_envelope = np.exp(-t / (room_size * damping * 0.5))
        
        noise = np.random.randn(reverb_length) * 0.5
        
        early_reflections = np.zeros(reverb_length)
        for i in range(8):
            delay = int(self.sample_rate * 0.01 * (i + 1))
            if delay < reverb_length:
                early_reflections[delay] = 0.8 ** (i + 1)
        
        if SCIPY_AVAILABLE:
            impulse_response = convolve(noise, early_reflections, mode='full')[:reverb_length]
        else:
            impulse_response = noise
        
        impulse_response = impulse_response * decay_envelope
        
        max_ir = np.max(np.abs(impulse_response))
        if max_ir > 0:
            impulse_response = impulse_response / max_ir
        
        if SCIPY_AVAILABLE:
            wet_signal = convolve(audio, impulse_response, mode='full')[:len(audio)]
        else:
            wet_signal = np.zeros_like(audio)
            for i in range(min(len(audio), len(impulse_response))):
                if i < len(audio) - 1:
                    wet_signal[i + 1:] += audio[i] * impulse_response[i]
        
        dry_signal = audio * (1.0 - wet_level)
        wet_signal = wet_signal * wet_level
        
        result = dry_signal + wet_signal
        
        max_amp = np.max(np.abs(result))
        if max_amp > 0:
            result = result / max_amp * np.max(np.abs(audio))
        
        return result
    
    def apply_compressor(
        self,
        audio: np.ndarray,
        threshold: float = 0.5,
        ratio: float = 4.0,
        attack_ms: float = 10.0,
        release_ms: float = 100.0
    ) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float64)
        
        attack_samples = int(attack_ms * self.sample_rate / 1000)
        release_samples = int(release_ms * self.sample_rate / 1000)
        
        abs_audio = np.abs(audio)
        
        envelope = np.zeros_like(abs_audio)
        
        for i in range(1, len(abs_audio)):
            if abs_audio[i] > envelope[i - 1]:
                coeff = np.exp(-1.0 / attack_samples)
            else:
                coeff = np.exp(-1.0 / release_samples)
            envelope[i] = abs_audio[i] * (1 - coeff) + envelope[i - 1] * coeff
        
        gain = np.ones_like(envelope)
        mask = envelope > threshold
        
        gain[mask] = threshold / (threshold + (envelope[mask] - threshold) / ratio)
        gain[mask] = gain[mask] / (envelope[mask] / threshold + 1e-10)
        
        result = audio * gain
        
        max_amp = np.max(np.abs(result))
        original_max = np.max(np.abs(audio))
        if max_amp > 0 and original_max > 0:
            result = result / max_amp * original_max
        
        return result
    
    def apply_distortion(
        self,
        audio: np.ndarray,
        drive: float = 0.5,
        tone: float = 0.5
    ) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float64)
        
        drive = np.clip(drive, 0.0, 1.0)
        tone = np.clip(tone, 0.0, 1.0)
        
        gain = 1.0 + 10.0 * drive
        
        distorted = audio * gain
        
        distorted = np.tanh(distorted)
        
        if tone > 0.5 and SCIPY_AVAILABLE:
            nyquist = self.sample_rate / 2
            cutoff = 1000 + 3000 * (tone - 0.5) * 2
            normal_cutoff = min(cutoff / nyquist, 0.99)
            
            b, a = butter(2, normal_cutoff, btype='low', analog=False)
            distorted = lfilter(b, a, distorted)
        
        max_amp = np.max(np.abs(distorted))
        if max_amp > 0:
            distorted = distorted / max_amp * np.max(np.abs(audio))
        
        return distorted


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


class ExpressiveGuitarProcessor:
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.effects = AudioEffectsProcessor(sample_rate)
        
        self.string_timbres = {
            0: {'base_brightness': 0.4, 'harmonic_decay': 0.7, 'attack': 0.03, 'noise': 0.02},
            1: {'base_brightness': 0.5, 'harmonic_decay': 0.75, 'attack': 0.025, 'noise': 0.018},
            2: {'base_brightness': 0.6, 'harmonic_decay': 0.8, 'attack': 0.02, 'noise': 0.015},
            3: {'base_brightness': 0.7, 'harmonic_decay': 0.85, 'attack': 0.018, 'noise': 0.012},
            4: {'base_brightness': 0.8, 'harmonic_decay': 0.9, 'attack': 0.015, 'noise': 0.01},
            5: {'base_brightness': 0.9, 'harmonic_decay': 0.95, 'attack': 0.012, 'noise': 0.008},
        }
        
        self.open_notes = np.array([82.41, 110.00, 146.83, 196.00, 246.94, 329.63])
        self.note_names = np.array(['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'])
        
    def _generate_harmonics_vectorized(
        self,
        frequency: float,
        num_samples: int,
        t: np.ndarray,
        volume: float,
        brightness: float,
        harmonic_decay: float
    ) -> np.ndarray:
        nyquist = self.sample_rate / 2
        
        max_harmonic = int(nyquist / frequency)
        if max_harmonic < 1:
            return np.zeros(num_samples, dtype=np.float64)
        
        harmonic_count = min(max_harmonic, 12)
        
        harmonics = np.arange(1, harmonic_count + 1, dtype=np.float64)
        harmonic_frequencies = harmonics * frequency
        
        harmonic_brightness_factor = 1.0 + (brightness - 0.5) * 0.5
        
        decay_factors = (harmonic_decay ** (harmonics - 1)) * harmonic_brightness_factor
        amplitudes = volume * decay_factors / harmonics
        
        amplitudes[0] *= 1.5
        if harmonic_count >= 2:
            amplitudes[1] *= 1.2
        
        phases = np.random.rand(harmonic_count) * 2 * np.pi
        
        wave = np.zeros(num_samples, dtype=np.float64)
        
        for i in range(harmonic_count):
            if harmonic_frequencies[i] < nyquist:
                wave += amplitudes[i] * np.sin(2 * np.pi * harmonic_frequencies[i] * t + phases[i])
        
        return wave
    
    def generate_guitar_tone_with_expression(
        self,
        frequency: float,
        velocity: float = 0.5,
        string_idx: int = 3,
        fret: int = 0,
        duration: float = 1.0,
        brightness_override: Optional[float] = None,
        reverb_amount: float = 0.2,
        distortion_amount: float = 0.0
    ) -> np.ndarray:
        num_samples = int(self.sample_rate * duration)
        t = np.linspace(0, duration, num_samples, endpoint=False)
        
        timbre = self.string_timbres.get(string_idx, self.string_timbres[3])
        
        expression = ExpressionMapping.analyze_expression(velocity * 200.0)
        
        volume = expression['volume']
        brightness = brightness_override if brightness_override is not None else expression['brightness']
        harmonic_decay = expression['harmonic_decay']
        attack_time = expression['attack_time']
        
        brightness = (brightness + timbre['base_brightness']) / 2
        
        wave = self._generate_harmonics_vectorized(
            frequency=frequency,
            num_samples=num_samples,
            t=t,
            volume=volume,
            brightness=brightness,
            harmonic_decay=harmonic_decay
        )
        
        decay_time = 0.15 + 0.1 * (1 - velocity)
        sustain_level = 0.3 + 0.2 * velocity
        release_time = 0.3 + 0.2 * velocity
        
        wave = self.effects.apply_volume_envelope(
            wave,
            attack_time=attack_time,
            decay_time=decay_time,
            sustain_level=sustain_level,
            release_time=release_time
        )
        
        noise = np.random.randn(num_samples) * timbre['noise'] * (1.5 - velocity)
        noise_envelope = np.exp(-t / 0.02)
        wave += noise * noise_envelope
        
        wave = self.effects.apply_brightness(wave, brightness)
        
        if velocity > 0.7:
            wave = self.effects.apply_compressor(
                wave,
                threshold=0.6,
                ratio=3.0,
                attack_ms=5.0,
                release_ms=50.0
            )
        
        if distortion_amount > 0:
            wave = self.effects.apply_distortion(wave, drive=distortion_amount, tone=brightness)
        
        if reverb_amount > 0:
            wave = self.effects.apply_reverb_convolution(
                wave,
                room_size=0.3 + 0.2 * velocity,
                damping=0.5,
                wet_level=reverb_amount
            )
        
        max_amp = np.max(np.abs(wave))
        if max_amp > 0:
            wave = wave / max_amp * 32767 * volume
        wave = wave.astype(np.int16)
        
        return wave
    
    def get_expression_metrics(self, velocity: float) -> Dict[str, float]:
        return ExpressionMapping.analyze_expression(velocity * 200.0)
    
    def get_note_name(self, frequency: float, string_idx: int = 0) -> str:
        if string_idx < 0 or string_idx >= 6 or frequency <= 0:
            return "Unknown"
        
        base_freq = self.open_notes[string_idx]
        
        semitones = np.round(12 * np.log2(frequency / base_freq))
        
        base_note_idx = np.array([4, 9, 2, 7, 11, 4])[string_idx]
        
        note_idx = int((base_note_idx + semitones) % 12)
        octave = int(2 + (base_note_idx + semitones) // 12)
        
        return f"{self.note_names[note_idx]}{octave}"
