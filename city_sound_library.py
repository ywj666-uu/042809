import numpy as np
from typing import Dict, Tuple, Optional, List, Any, Callable
from dataclasses import dataclass
import random


@dataclass
class CityLandmarkSound:
    name: str
    landmark_name: str
    description: str
    category: str
    base_frequency: float
    duration: float
    color: Tuple[int, int, int]
    sound_generator: str


class ChangchunLandmarkLibrary:
    LANDMARKS = {
        'manchu_palace': CityLandmarkSound(
            name='manchu_palace',
            landmark_name='伪满皇宫',
            description='历史悠久的宫廷钟声，带有庄重感和回音',
            category='atmosphere',
            base_frequency=110.0,
            duration=2.5,
            color=(180, 140, 100),
            sound_generator='palace_bell'
        ),
        'changchun_film_studio': CityLandmarkSound(
            name='changchun_film_studio',
            landmark_name='长影旧址',
            description='电影胶片滚动声，复古电影院氛围',
            category='percussion',
            base_frequency=200.0,
            duration=1.5,
            color=(150, 50, 50),
            sound_generator='film_projector'
        ),
        'eight_departments': CityLandmarkSound(
            name='eight_departments',
            landmark_name='伪满八大部',
            description='历史建筑的宏伟回响，管风琴音色',
            category='atmosphere',
            base_frequency=88.0,
            duration=3.0,
            color=(100, 80, 120),
            sound_generator='organ_hall'
        ),
        'jingyue_tan': CityLandmarkSound(
            name='jingyue_tan',
            landmark_name='净月潭',
            description='自然环境音，湖水波动与鸟鸣',
            category='ambient',
            base_frequency=440.0,
            duration=2.0,
            color=(50, 150, 100),
            sound_generator='nature_water'
        ),
        'changchun_station': CityLandmarkSound(
            name='changchun_station',
            landmark_name='长春站',
            description='现代交通枢纽的节奏感，齿轮与机械声',
            category='percussion',
            base_frequency=150.0,
            duration=1.0,
            color=(100, 100, 100),
            sound_generator='mechanical_beat'
        ),
        'nanhua_gong': CityLandmarkSound(
            name='nanhua_gong',
            landmark_name='南湖公园',
            description='园林宁静氛围，风吹树叶声',
            category='ambient',
            base_frequency=300.0,
            duration=1.8,
            color=(80, 180, 80),
            sound_generator='wind_leaves'
        ),
        'cultural_square': CityLandmarkSound(
            name='cultural_square',
            landmark_name='文化广场',
            description='开阔广场的回声，鸽群与喷泉',
            category='atmosphere',
            base_frequency=220.0,
            duration=2.2,
            color=(150, 150, 200),
            sound_generator='plaza_echo'
        ),
        'automobile_museum': CityLandmarkSound(
            name='automobile_museum',
            landmark_name='汽车博物馆',
            description='引擎轰鸣声，工业时代的力量感',
            category='percussion',
            base_frequency=120.0,
            duration=1.2,
            color=(50, 50, 80),
            sound_generator='engine_roar'
        ),
    }
    
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.landmarks = self.LANDMARKS.copy()
        
        self._wave_amplitude = 0.3
        self._reverb_amount = 0.3
    
    def get_landmark_names(self) -> List[str]:
        return [lm.landmark_name for lm in self.landmarks.values()]
    
    def get_landmark_by_name(self, name: str) -> Optional[CityLandmarkSound]:
        for lm in self.landmarks.values():
            if lm.landmark_name == name or lm.name == name:
                return lm
        return None
    
    def generate_sound(
        self,
        landmark_name: str,
        velocity: float = 1.0,
        duration: Optional[float] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        landmark = self.get_landmark_by_name(landmark_name)
        
        if landmark is None:
            return self._generate_default_sound(velocity), {'name': 'default', 'landmark': '未知'}
        
        actual_duration = duration if duration is not None else landmark.duration
        
        generator = self._get_generator(landmark.sound_generator)
        
        wave = generator(
            frequency=landmark.base_frequency,
            duration=actual_duration,
            velocity=velocity
        )
        
        info = {
            'name': landmark.name,
            'landmark': landmark.landmark_name,
            'description': landmark.description,
            'category': landmark.category,
            'base_frequency': landmark.base_frequency,
            'duration': actual_duration,
            'color': landmark.color
        }
        
        return wave, info
    
    def _get_generator(self, generator_name: str) -> Callable:
        generators = {
            'palace_bell': self._generate_palace_bell,
            'film_projector': self._generate_film_projector,
            'organ_hall': self._generate_organ_hall,
            'nature_water': self._generate_nature_water,
            'mechanical_beat': self._generate_mechanical_beat,
            'wind_leaves': self._generate_wind_leaves,
            'plaza_echo': self._generate_plaza_echo,
            'engine_roar': self._generate_engine_roar,
        }
        return generators.get(generator_name, self._generate_default_sound)
    
    def _generate_palace_bell(
        self,
        frequency: float,
        duration: float,
        velocity: float
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        fundamental = np.sin(2 * np.pi * frequency * t)
        
        harmonic2 = 0.5 * np.sin(2 * np.pi * frequency * 2.0 * t)
        harmonic3 = 0.3 * np.sin(2 * np.pi * frequency * 3.5 * t)
        harmonic5 = 0.15 * np.sin(2 * np.pi * frequency * 5.2 * t)
        
        inharmonic = 0.1 * np.sin(2 * np.pi * frequency * 1.414 * t)
        
        wave = fundamental + harmonic2 + harmonic3 + harmonic5 + inharmonic
        
        attack = np.clip(t * 20.0, 0.0, 1.0)
        decay = np.exp(-t * 1.5)
        
        envelope = attack * decay
        
        wave = wave * envelope * velocity * self._wave_amplitude
        
        wave = self._apply_reverb(wave, 0.6)
        
        return wave
    
    def _generate_film_projector(
        self,
        frequency: float,
        duration: float,
        velocity: float
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        frame_rate = 24.0
        frame_period = 1.0 / frame_rate
        
        click_train = np.zeros_like(t)
        for i in range(int(duration * frame_rate) + 1):
            click_start = int(i * frame_period * self.sample_rate)
            click_end = int((i * frame_period + 0.005) * self.sample_rate)
            if click_start < len(t):
                click_train[click_start:min(click_end, len(t))] = 1.0
        
        film_rumble = 0.3 * np.random.randn(len(t))
        
        rumble_filter = np.exp(-t * 20)
        film_rumble = np.convolve(film_rumble, rumble_filter, mode='same')
        
        gear_click = 0.7 * np.sin(2 * np.pi * 10 * t) * click_train
        
        wave = film_rumble + gear_click
        
        envelope = np.ones_like(t)
        envelope[:int(0.1 * self.sample_rate)] = np.linspace(0, 1, int(0.1 * self.sample_rate))
        envelope[-int(0.1 * self.sample_rate):] = np.linspace(1, 0, int(0.1 * self.sample_rate))
        
        wave = wave * envelope * velocity * self._wave_amplitude
        
        return wave
    
    def _generate_organ_hall(
        self,
        frequency: float,
        duration: float,
        velocity: float
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        pipe_sound = np.sin(2 * np.pi * frequency * t)
        pipe_sound += 0.5 * np.sin(2 * np.pi * frequency * 2 * t)
        pipe_sound += 0.25 * np.sin(2 * np.pi * frequency * 4 * t)
        
        pipe_sound += 0.02 * np.random.randn(len(t))
        
        tremolo = 1.0 + 0.05 * np.sin(2 * np.pi * 5 * t)
        pipe_sound = pipe_sound * tremolo
        
        attack = np.clip(t * 5.0, 0.0, 1.0)
        sustain = 0.95
        release = np.exp(-(t - duration * 0.8) * 8.0)
        release[t < duration * 0.8] = 1.0
        
        envelope = attack * sustain * release
        
        wave = pipe_sound * envelope * velocity * self._wave_amplitude
        
        wave = self._apply_reverb(wave, 0.8)
        
        return wave
    
    def _generate_nature_water(
        self,
        frequency: float,
        duration: float,
        velocity: float
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        water_noise = np.random.randn(len(t))
        
        lp_kernel = np.exp(-t * 30)
        water_bass = np.convolve(water_noise, lp_kernel, mode='same')
        
        hp_kernel = np.exp(-t * 100)
        water_splash = np.convolve(water_noise, hp_kernel, mode='same')
        
        bird_freqs = [frequency * 2, frequency * 2.5, frequency * 3]
        bird_sound = np.zeros_like(t)
        for bf in bird_freqs:
            bird_envelope = np.zeros_like(t)
            burst_start = random.uniform(0.2, duration - 0.5)
            burst_dur = random.uniform(0.1, 0.3)
            burst_mask = (t > burst_start) & (t < burst_start + burst_dur)
            bird_envelope[burst_mask] = 1.0
            bird_sound += 0.1 * np.sin(2 * np.pi * bf * t) * bird_envelope
        
        wave = 0.5 * water_bass + 0.3 * water_splash + bird_sound
        
        wave = wave * velocity * self._wave_amplitude
        
        return wave
    
    def _generate_mechanical_beat(
        self,
        frequency: float,
        duration: float,
        velocity: float
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        beat_rate = 2.0
        
        beat_wave = np.zeros_like(t)
        
        for beat in np.arange(0, duration, 1.0 / beat_rate):
            beat_idx = int(beat * self.sample_rate)
            
            if beat_idx < len(t):
                beat_duration = int(0.15 * self.sample_rate)
                beat_end = min(beat_idx + beat_duration, len(t))
                
                click_env = np.exp(-np.arange(beat_end - beat_idx) * 30.0)
                
                gear_sound = np.sin(2 * np.pi * frequency * np.arange(beat_end - beat_idx) / self.sample_rate)
                gear_sound += 0.5 * np.sin(2 * np.pi * frequency * 3 * np.arange(beat_end - beat_idx) / self.sample_rate)
                
                beat_wave[beat_idx:beat_end] += gear_sound * click_env
        
        metal_rattle = 0.15 * np.random.randn(len(t))
        rattle_env = 1.0 - beat_wave
        metal_rattle = metal_rattle * rattle_env
        
        wave = beat_wave + metal_rattle
        
        wave = wave * velocity * self._wave_amplitude
        
        return wave
    
    def _generate_wind_leaves(
        self,
        frequency: float,
        duration: float,
        velocity: float
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        wind_noise = np.random.randn(len(t))
        
        wind_mod = 1.0 + 0.3 * np.sin(2 * np.pi * 0.2 * t)
        wind_noise = wind_noise * wind_mod
        
        lp_cutoff = 500.0
        wind_lp = np.convolve(wind_noise, np.exp(-t * lp_cutoff), mode='same')
        
        rustle_rate = 15.0
        rustle_envelope = np.zeros_like(t)
        for i in range(int(duration * rustle_rate)):
            rustle_time = i / rustle_rate
            if random.random() > 0.5:
                rustle_idx = int(rustle_time * self.sample_rate)
                rustle_dur = int(0.05 * self.sample_rate)
                rustle_end = min(rustle_idx + rustle_dur, len(t))
                rustle_env = np.exp(-np.arange(rustle_end - rustle_idx) * 100.0)
                rustle_envelope[rustle_idx:rustle_end] += rustle_env
        
        leaf_rustle = 0.5 * np.random.randn(len(t)) * rustle_envelope
        
        wave = 0.4 * wind_lp + 0.6 * leaf_rustle
        
        wave = wave * velocity * self._wave_amplitude
        
        return wave
    
    def _generate_plaza_echo(
        self,
        frequency: float,
        duration: float,
        velocity: float
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        base_tone = np.sin(2 * np.pi * frequency * t)
        base_tone += 0.3 * np.sin(2 * np.pi * frequency * 3 * t)
        
        fountain_noise = np.random.randn(len(t))
        fountain_lp = np.convolve(fountain_noise, np.exp(-t * 20), mode='same')
        
        pigeon_flutter = np.zeros_like(t)
        for i in range(5):
            flutter_time = random.uniform(0.1, duration - 0.3)
            flutter_idx = int(flutter_time * self.sample_rate)
            flutter_dur = int(0.2 * self.sample_rate)
            flutter_end = min(flutter_idx + flutter_dur, len(t))
            flutter_env = np.exp(-np.arange(flutter_end - flutter_idx) * 8.0)
            flutter_sound = np.sin(2 * np.pi * 12 * np.arange(flutter_end - flutter_idx) / self.sample_rate)
            pigeon_flutter[flutter_idx:flutter_end] += 0.2 * flutter_sound * flutter_env
        
        wave = 0.3 * base_tone + 0.4 * fountain_lp + 0.3 * pigeon_flutter
        
        wave = self._apply_reverb(wave, 0.9)
        
        wave = wave * velocity * self._wave_amplitude
        
        return wave
    
    def _generate_engine_roar(
        self,
        frequency: float,
        duration: float,
        velocity: float
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        engine_rate = frequency
        
        cylinder_fire = np.zeros_like(t)
        for fire_time in np.arange(0, duration, 1.0 / engine_rate):
            fire_idx = int(fire_time * self.sample_rate)
            if fire_idx < len(t):
                fire_dur = int(0.05 * self.sample_rate)
                fire_end = min(fire_idx + fire_dur, len(t))
                fire_env = np.exp(-np.arange(fire_end - fire_idx) * 50.0)
                
                explosion_sound = np.sin(2 * np.pi * 80 * np.arange(fire_end - fire_idx) / self.sample_rate)
                explosion_sound += 0.5 * np.random.randn(fire_end - fire_idx)
                
                cylinder_fire[fire_idx:fire_end] += explosion_sound * fire_env
        
        exhaust_rumble = 0.3 * np.random.randn(len(t))
        exhaust_rumble = np.convolve(exhaust_rumble, np.exp(-t * 10), mode='same')
        
        valve_click = np.zeros_like(t)
        for valve_time in np.arange(0, duration, 2.0 / engine_rate):
            valve_idx = int(valve_time * self.sample_rate)
            if valve_idx < len(t):
                valve_click[valve_idx:min(valve_idx + 10, len(t))] += 0.2
        
        wave = cylinder_fire + exhaust_rumble + valve_click
        
        attack = np.clip(t * 10.0, 0.0, 1.0)
        wave = wave * attack * velocity * self._wave_amplitude
        
        return wave
    
    def _generate_default_sound(self, velocity: float) -> np.ndarray:
        duration = 1.0
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        wave = np.sin(2 * np.pi * 440 * t)
        envelope = np.exp(-t * 3.0)
        wave = wave * envelope * velocity * self._wave_amplitude
        
        return wave
    
    def _apply_reverb(self, wave: np.ndarray, amount: float) -> np.ndarray:
        if amount <= 0:
            return wave
        
        delay_samples = int(0.05 * self.sample_rate)
        decay = 0.6 * amount
        
        reverb_wave = np.zeros_like(wave)
        for i in range(3):
            delay = delay_samples * (i + 1)
            decay_factor = decay ** (i + 1)
            if delay < len(wave):
                reverb_wave[delay:] += wave[:-delay] * decay_factor
        
        return wave + reverb_wave * 0.3
    
    def get_random_landmark(self) -> Tuple[CityLandmarkSound, np.ndarray, Dict]:
        landmark_key = random.choice(list(self.landmarks.keys()))
        landmark = self.landmarks[landmark_key]
        
        wave, info = self.generate_sound(landmark.name)
        
        return landmark, wave, info
    
    def get_landmarks_by_category(self, category: str) -> List[CityLandmarkSound]:
        return [lm for lm in self.landmarks.values() if lm.category == category]


class LandmarkSoundVisualizer:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        
        self.panel_x = int(width * 0.02)
        self.panel_y = int(height * 0.05)
        self.panel_width = int(width * 0.2)
        self.panel_height = int(height * 0.45)
        
        self.active_landmark: Optional[str] = None
        self.playing_animation = 0.0
    
    def render(self, img, library: ChangchunLandmarkLibrary) -> np.ndarray:
        import cv2
        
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
            (100, 150, 255),
            2
        )
        
        cv2.putText(
            overlay,
            "🏛️ 长春地标音效",
            (self.panel_x + 10, self.panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (100, 150, 255),
            2
        )
        
        landmarks = list(library.landmarks.values())
        start_y = self.panel_y + 50
        
        for i, landmark in enumerate(landmarks[:7]):
            item_y = start_y + i * 30
            
            is_active = (self.active_landmark == landmark.name)
            color = landmark.color if is_active else (100, 100, 100)
            
            if is_active:
                cv2.rectangle(
                    overlay,
                    (self.panel_x + 5, item_y - 5),
                    (self.panel_x + self.panel_width - 5, item_y + 25),
                    (landmark.color[0] // 2, landmark.color[1] // 2, landmark.color[2] // 2),
                    -1
                )
            
            cv2.putText(
                overlay,
                f"[{i + 1}] {landmark.landmark_name}",
                (self.panel_x + 10, item_y + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1 if not is_active else 2
            )
        
        cv2.putText(
            overlay,
            "按数字键1-8触发",
            (self.panel_x + 10, self.panel_y + self.panel_height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        alpha = 0.8
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def set_active_landmark(self, landmark_name: Optional[str]):
        self.active_landmark = landmark_name
