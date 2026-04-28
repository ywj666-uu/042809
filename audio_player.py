import numpy as np
import pygame
import time
from typing import Dict, Optional, Tuple, Any

from audio_effects import ExpressiveGuitarProcessor, AudioEffectsProcessor


class ExpressiveAudioPlayer:
    def __init__(self, sample_rate: int = 44100, buffer_size: int = 512):
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size
        
        pygame.mixer.init(
            frequency=sample_rate,
            size=-16,
            channels=2,
            buffer=buffer_size
        )
        
        self.guitar_processor = ExpressiveGuitarProcessor(sample_rate)
        self.effects_processor = AudioEffectsProcessor(sample_rate)
        
        self.current_sound: Optional[pygame.mixer.Sound] = None
        self.is_playing = False
        self.current_expression: Dict[str, float] = {}
        
        self.reverb_amount = 0.25
        self.distortion_amount = 0.0
        self.brightness_override: Optional[float] = None
    
    def generate_expressive_tone(
        self,
        frequency: float,
        velocity: float = 0.5,
        string_idx: int = 3,
        fret: int = 0,
        duration: float = 1.5,
        expression_params: Optional[Dict[str, Any]] = None
    ) -> np.ndarray:
        if expression_params is None:
            expression_params = {}
        
        actual_velocity = expression_params.get('velocity', velocity)
        actual_brightness = expression_params.get('brightness', 0.5)
        
        if self.brightness_override is not None:
            actual_brightness = self.brightness_override
        
        wave = self.guitar_processor.generate_guitar_tone_with_expression(
            frequency=frequency,
            velocity=actual_velocity,
            string_idx=string_idx,
            fret=fret,
            duration=duration,
            brightness_override=actual_brightness,
            reverb_amount=self.reverb_amount,
            distortion_amount=self.distortion_amount
        )
        
        return wave
    
    def play_note_with_expression(
        self,
        frequency: float,
        velocity: float = 0.5,
        string_idx: int = 3,
        fret: int = 0,
        duration: float = 1.5,
        expression_params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if self.current_sound:
            self.current_sound.stop()
        
        if frequency <= 0:
            return {'status': 'error', 'message': 'Invalid frequency'}
        
        try:
            wave = self.generate_expressive_tone(
                frequency=frequency,
                velocity=velocity,
                string_idx=string_idx,
                fret=fret,
                duration=duration,
                expression_params=expression_params
            )
            
            if wave.ndim == 1:
                stereo_wave = np.column_stack((wave, wave))
            else:
                stereo_wave = wave
            
            wave_bytes = stereo_wave.tobytes()
            
            self.current_sound = pygame.mixer.Sound(wave_bytes)
            
            actual_volume = expression_params.get('volume', 0.5) if expression_params else 0.5
            self.current_sound.set_volume(actual_volume)
            
            self.current_sound.play()
            self.is_playing = True
            
            if expression_params:
                self.current_expression = expression_params.copy()
            
            expression_metrics = self.guitar_processor.get_expression_metrics(
                expression_params.get('raw_velocity', velocity * 200) if expression_params else velocity * 200
            )
            
            return {
                'status': 'success',
                'frequency': frequency,
                'velocity': velocity,
                'string': string_idx,
                'fret': fret,
                'expression_metrics': expression_metrics,
                'user_params': expression_params
            }
            
        except Exception as e:
            return {'status': 'error', 'message': str(e)}
    
    def stop(self):
        if self.current_sound:
            self.current_sound.stop()
        self.is_playing = False
    
    def set_reverb(self, amount: float):
        self.reverb_amount = max(0.0, min(1.0, amount))
    
    def set_distortion(self, amount: float):
        self.distortion_amount = max(0.0, min(1.0, amount))
    
    def set_brightness(self, brightness: float):
        self.brightness_override = max(0.0, min(1.0, brightness)) if brightness is not None else None
    
    def set_volume(self, volume: float):
        if self.current_sound and self.is_playing:
            self.current_sound.set_volume(max(0.0, min(1.0, volume)))
    
    def quit(self):
        pygame.mixer.quit()
    
    def get_current_expression(self) -> Dict[str, Any]:
        return self.current_expression.copy()


class AudioPlayer:
    def __init__(self, sample_rate=44100, duration=0.5):
        self.sample_rate = sample_rate
        self.duration = duration
        self.volume = 0.5
        
        pygame.mixer.init(frequency=sample_rate, size=-16, channels=2, buffer=512)
        
        self.current_sound = None
        self.is_playing = False
        
    def generate_guitar_tone(self, frequency, volume=0.5, duration=0.5):
        num_samples = int(self.sample_rate * duration)
        
        t = np.linspace(0, duration, num_samples, endpoint=False)
        
        wave = np.zeros(num_samples)
        
        harmonic_weights = [1.0, 0.5, 0.3, 0.2, 0.15, 0.1]
        for harmonic, weight in enumerate(harmonic_weights, 1):
            if harmonic * frequency < self.sample_rate / 2:
                wave += weight * np.sin(2 * np.pi * harmonic * frequency * t)
        
        attack_time = 0.02
        decay_time = 0.15
        sustain_level = 0.3
        release_time = duration - attack_time - decay_time
        
        attack_samples = int(attack_time * self.sample_rate)
        decay_samples = int(decay_time * self.sample_rate)
        release_samples = int(release_time * self.sample_rate)
        sustain_samples = num_samples - attack_samples - decay_samples - release_samples
        
        envelope = np.ones(num_samples)
        
        envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
        
        envelope[attack_samples:attack_samples + decay_samples] = np.linspace(1, sustain_level, decay_samples)
        
        envelope[attack_samples + decay_samples:attack_samples + decay_samples + sustain_samples] = sustain_level
        
        if release_samples > 0:
            envelope[-release_samples:] = np.linspace(sustain_level, 0, release_samples)
        
        wave = wave * envelope
        
        noise = np.random.randn(num_samples) * 0.01
        noise_envelope = np.exp(-t / 0.01)
        wave += noise * noise_envelope
        
        wave = wave * volume
        
        max_amp = np.max(np.abs(wave))
        if max_amp > 0:
            wave = wave / max_amp * 32767
        wave = wave.astype(np.int16)
        
        stereo_wave = np.column_stack((wave, wave))
        
        return stereo_wave.tobytes()
    
    def play_note(self, frequency, volume=0.5, duration=0.5):
        if self.current_sound:
            self.current_sound.stop()
        
        if frequency <= 0:
            return
        
        try:
            wave_data = self.generate_guitar_tone(frequency, volume, duration)
            self.current_sound = pygame.mixer.Sound(wave_data)
            self.current_sound.set_volume(volume)
            self.current_sound.play()
            self.is_playing = True
        except Exception as e:
            print(f"Error playing note: {e}")
    
    def stop(self):
        if self.current_sound:
            self.current_sound.stop()
        self.is_playing = False
    
    def set_volume(self, volume):
        self.volume = max(0.0, min(1.0, volume))
        if self.current_sound and self.is_playing:
            self.current_sound.set_volume(self.volume)
    
    def quit(self):
        pygame.mixer.quit()


class GuitarSoundGenerator:
    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        
        self.string_names = ['E2', 'A2', 'D3', 'G3', 'B3', 'E4']
        self.string_frequencies = [82.41, 110.00, 146.83, 196.00, 246.94, 329.63]
        
        self.note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        self.string_timbres = {
            0: {'harmonic_decay': 0.7, 'attack': 0.03, 'noise': 0.02},
            1: {'harmonic_decay': 0.75, 'attack': 0.025, 'noise': 0.018},
            2: {'harmonic_decay': 0.8, 'attack': 0.02, 'noise': 0.015},
            3: {'harmonic_decay': 0.85, 'attack': 0.018, 'noise': 0.012},
            4: {'harmonic_decay': 0.9, 'attack': 0.015, 'noise': 0.01},
            5: {'harmonic_decay': 0.95, 'attack': 0.012, 'noise': 0.008},
        }
    
    def get_note_name(self, frequency, string_idx=0):
        base_freq = self.string_frequencies[string_idx]
        
        if base_freq == 0:
            return "Unknown"
        
        semitones = int(round(12 * np.log2(frequency / base_freq)))
        
        base_note_idx = {
            82.41: 4,
            110.00: 9,
            146.83: 2,
            196.00: 7,
            246.94: 11,
            329.63: 4
        }.get(base_freq, 0)
        
        note_idx = (base_note_idx + semitones) % 12
        octave = 2 + (base_note_idx + semitones) // 12
        
        return f"{self.note_names[note_idx]}{octave}"
    
    def generate_string_sound(self, string_idx, fret, volume=0.5, duration=0.5):
        base_freq = self.string_frequencies[string_idx]
        frequency = base_freq * (2 ** (fret / 12))
        
        timbre = self.string_timbres.get(string_idx, self.string_timbres[0])
        
        num_samples = int(self.sample_rate * duration)
        t = np.linspace(0, duration, num_samples, endpoint=False)
        
        wave = np.zeros(num_samples)
        
        max_harmonic = int(self.sample_rate / (2 * frequency))
        for harmonic in range(1, min(max_harmonic + 1, 10)):
            harmonic_freq = harmonic * frequency
            if harmonic_freq < self.sample_rate / 2:
                amplitude = volume * (timbre['harmonic_decay'] ** (harmonic - 1)) / harmonic
                wave += amplitude * np.sin(2 * np.pi * harmonic_freq * t)
        
        attack_time = timbre['attack']
        decay_time = 0.2
        sustain_level = 0.4
        release_time = duration - attack_time - decay_time
        
        attack_samples = int(attack_time * self.sample_rate)
        decay_samples = int(decay_time * self.sample_rate)
        release_samples = max(0, int(release_time * self.sample_rate))
        sustain_samples = num_samples - attack_samples - decay_samples - release_samples
        
        envelope = np.ones(num_samples)
        
        if attack_samples > 0:
            envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
        
        if decay_samples > 0:
            envelope[attack_samples:attack_samples + decay_samples] = np.linspace(
                1, sustain_level, decay_samples
            )
        
        if sustain_samples > 0:
            envelope[attack_samples + decay_samples:attack_samples + decay_samples + sustain_samples] = sustain_level
        
        if release_samples > 0 and release_samples < num_samples:
            start_idx = num_samples - release_samples
            envelope[start_idx:] = np.linspace(sustain_level, 0, release_samples)
        
        wave = wave * envelope
        
        noise = np.random.randn(num_samples) * timbre['noise']
        noise_envelope = np.exp(-t / 0.02)
        wave += noise * noise_envelope
        
        max_amp = np.max(np.abs(wave))
        if max_amp > 0:
            wave = wave / max_amp
        
        return wave, self.get_note_name(frequency, string_idx)
