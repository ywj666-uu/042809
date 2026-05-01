import cv2
import numpy as np
import pygame
from typing import Dict, Tuple, Optional, List, Any
import time
import sys

from visual_perception import (
    VisualPerceptionEngine,
    DetectionResult,
    BuildingLandmark,
    CHANGCHUN_INDUSTRIAL_LANDMARKS
)

from timbre_mapping import (
    IndustrialSoundEngine,
    AudioParameters,
    SynthesisPreset,
    SYNTHESIS_PRESETS
)

from gesture_interaction import (
    GestureInteractionEngine,
    GestureState,
    AREffectsRenderer
)


class IndustrialHeritageGuitar:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        sample_rate: int = 44100,
        use_yolo: bool = False
    ):
        self.width = width
        self.height = height
        self.sample_rate = sample_rate
        
        self.cap = cv2.VideoCapture(0)
        self.cap.set(3, width)
        self.cap.set(4, height)
        
        self.vision_engine = VisualPerceptionEngine(
            model_path=None if not use_yolo else None,
            confidence_threshold=0.5
        )
        
        self.sound_engine = IndustrialSoundEngine(sample_rate=sample_rate)
        
        self.gesture_engine = GestureInteractionEngine(width=width, height=height)
        
        self._init_audio()
        
        self.is_running = True
        self.p_time = 0
        
        self.current_landmark: Optional[BuildingLandmark] = None
        self.current_detection: Optional[DetectionResult] = None
        self.current_parameters: Optional[AudioParameters] = None
        
        self.last_note_time = 0
        self.note_cooldown = 0.08
        
        self.note_history: List[Dict[str, Any]] = []
        
        self.pitch_offset = 0.0
        
        self.scale_frequencies = self._generate_scale()
        
        print("\n" + "=" * 80)
        print("    长春工业遗产空气吉他 v1.0")
        print("    Changchun Industrial Heritage Air Guitar")
        print("=" * 80)
        print("\n🏛️  支持的工业遗产地标:")
        for key, landmark in CHANGCHUN_INDUSTRIAL_LANDMARKS.items():
            print(f"  • {landmark.name} ({landmark.era}) - {landmark.description[:40]}...")
            print(f"    音色预设: {landmark.sound_preset}, 基频: {landmark.base_frequency}Hz")
        print("\n🎮 使用说明:")
        print("  • 右手: 上下/左右摆动 = 虚拟拨片拨弦")
        print("  • 左手: 垂直位置控制音高, 捏合控制音量")
        print("  • 系统会自动检测摄像头中的建筑并映射音色")
        print("\n⌨️  按键控制:")
        print("  'q' - 退出程序")
        print("  '1'-'6' - 手动选择地标音色")
        print("  'r' - 重置音色预设")
        print("  'd' - 切换调试信息显示")
        print("\n💡 提示: 将摄像头对准建筑图片或真实建筑来体验工业音色!")
        print("-" * 80 + "\n")
    
    def _generate_scale(self) -> List[float]:
        base_freqs = [55.0, 65.41, 73.42, 82.41, 98.0, 110.0, 123.47, 130.81]
        scale = []
        for octave in range(3):
            for freq in base_freqs:
                scale.append(freq * (2 ** octave))
        return scale
    
    def _init_audio(self):
        pygame.mixer.init(
            frequency=self.sample_rate,
            size=-16,
            channels=2,
            buffer=4096
        )
        pygame.mixer.set_num_channels(16)
        
        print(f"[音频] 初始化完成 - 采样率: {self.sample_rate}Hz, 通道数: 16")
    
    def _get_note_name(self, frequency: float) -> str:
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        if frequency <= 0:
            return 'N/A'
        
        midi_note = int(12 * np.log2(frequency / 440.0) + 69)
        octave = (midi_note // 12) - 1
        note_idx = midi_note % 12
        
        return f"{note_names[note_idx]}{octave}"
    
    def _select_landmark_manual(self, index: int):
        landmark_keys = list(CHANGCHUN_INDUSTRIAL_LANDMARKS.keys())
        if 0 <= index < len(landmark_keys):
            key = landmark_keys[index]
            landmark = CHANGCHUN_INDUSTRIAL_LANDMARKS[key]
            
            self.current_landmark = landmark
            
            features = {
                'base_frequency': landmark.base_frequency,
                'glass_ratio': landmark.glass_area_ratio,
                'steel_density': landmark.steel_density,
                'brick_ratio': landmark.brick_ratio,
                'concrete_ratio': landmark.concrete_ratio,
                'harmonic_complexity': landmark.harmonic_complexity,
                'sound_preset': landmark.sound_preset,
                'landmark_name': landmark.name,
                'landmark_id': landmark.landmark_id,
                'confidence': 1.0,
            }
            
            self.current_parameters = self.sound_engine.update_building_features(features)
            
            self.gesture_engine.update_landmark_info(
                landmark.name,
                landmark.primary_color
            )
            
            print(f"\n[手动选择] 地标: {landmark.name}")
            print(f"             时代: {landmark.era}")
            print(f"             预设: {landmark.sound_preset}")
            print(f"             基频: {landmark.base_frequency}Hz")
    
    def _play_note(
        self,
        velocity: float = 1.0,
        pitch_offset: float = 0.0,
        duration: float = 1.5
    ):
        current_time = time.time()
        if current_time - self.last_note_time < self.note_cooldown:
            return
        
        if self.current_parameters is None:
            self._select_landmark_manual(0)
            if self.current_parameters is None:
                return
        
        wave, params = self.sound_engine.generate_industrial_sound(
            duration=duration,
            velocity=velocity,
            pitch_offset=pitch_offset
        )
        
        if params is None:
            return
        
        self.last_note_time = current_time
        
        try:
            wave_stereo = np.stack([wave, wave], axis=1)
            wave_int16 = (wave_stereo * 32767).astype(np.int16)
            
            sound = pygame.sndarray.make_sound(wave_int16)
            sound.set_volume(min(1.0, velocity * 1.5))
            sound.play()
            
            play_freq = params.base_frequency * (2 ** (pitch_offset / 12.0))
            note_name = self._get_note_name(play_freq)
            
            if self.gesture_engine.right_hand_state:
                hand_pos = self.gesture_engine.right_hand_state.hand_position
            else:
                hand_pos = (self.width // 2, self.height // 2)
            
            self.gesture_engine.trigger_note_visual(
                position=hand_pos,
                frequency=play_freq,
                volume=velocity,
                note_name=note_name
            )
            
            note_info = {
                'time': current_time,
                'frequency': play_freq,
                'note_name': note_name,
                'velocity': velocity,
                'landmark': params.landmark_name,
                'preset': params.sound_preset,
            }
            self.note_history.append(note_info)
            
            if len(self.note_history) > 50:
                self.note_history = self.note_history[-30:]
            
            print(
                f"[演奏] 音符: {note_name:5s} | "
                f"频率: {play_freq:7.1f}Hz | "
                f"力度: {velocity:.2f} | "
                f"地标: {params.landmark_name}"
            )
            
        except Exception as e:
            print(f"[音频] 播放错误: {e}")
    
    def _draw_debug_info(self, img: np.ndarray) -> np.ndarray:
        import cv2
        
        overlay = img.copy()
        h, w = overlay.shape[:2]
        
        panel_x = 10
        panel_y = 30
        panel_width = 380
        panel_height = 200
        
        cv2.rectangle(
            overlay,
            (panel_x - 5, panel_y - 25),
            (panel_x + panel_width, panel_y + panel_height),
            (20, 20, 40),
            -1
        )
        cv2.rectangle(
            overlay,
            (panel_x - 5, panel_y - 25),
            (panel_x + panel_width, panel_y + panel_height),
            (180, 140, 80),
            2
        )
        
        cv2.putText(
            overlay,
            "🏛️  长春工业遗产空气吉他",
            (panel_x, panel_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (180, 140, 80),
            2
        )
        
        text_y = panel_y + 15
        line_spacing = 22
        
        if self.current_landmark:
            landmark = self.current_landmark
            cv2.putText(
                overlay,
                f"当前地标: {landmark.name}",
                (panel_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
            text_y += line_spacing
            
            cv2.putText(
                overlay,
                f"建筑年代: {landmark.era} | 预设: {landmark.sound_preset}",
                (panel_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1
            )
            text_y += line_spacing
        
        if self.current_parameters:
            p = self.current_parameters
            cv2.putText(
                overlay,
                f"基频: {p.base_frequency:.1f}Hz | 谐波: {p.harmonic_count}",
                (panel_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (150, 200, 255),
                1
            )
            text_y += line_spacing
            
            cv2.putText(
                overlay,
                f"包络: A={p.attack_time:.3f}s D={p.decay_time:.3f}s S={p.sustain_level:.1f} R={p.release_time:.3f}s",
                (panel_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (150, 200, 255),
                1
            )
            text_y += line_spacing
            
            cv2.putText(
                overlay,
                f"滤波: {p.filter_type} {p.filter_cutoff:.0f}Hz | 失真: {p.distortion_amount:.2f} | 混响: {p.reverb_amount:.2f}",
                (panel_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (150, 200, 255),
                1
            )
            text_y += line_spacing
        
        if self.note_history:
            last_note = self.note_history[-1]
            cv2.putText(
                overlay,
                f"最近演奏: {last_note['note_name']} ({last_note['frequency']:.1f}Hz) 力度: {last_note['velocity']:.2f}",
                (panel_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (100, 255, 150),
                1
            )
        
        alpha = 0.85
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def _draw_landmark_list(self, img: np.ndarray) -> np.ndarray:
        import cv2
        
        overlay = img.copy()
        h, w = overlay.shape[:2]
        
        panel_x = w - 220
        panel_y = 30
        panel_width = 210
        
        landmark_items = list(CHANGCHUN_INDUSTRIAL_LANDMARKS.items())
        
        panel_height = 30 + len(landmark_items) * 28 + 30
        
        cv2.rectangle(
            overlay,
            (panel_x - 5, panel_y - 5),
            (panel_x + panel_width, panel_y + panel_height),
            (20, 20, 40),
            -1
        )
        cv2.rectangle(
            overlay,
            (panel_x - 5, panel_y - 5),
            (panel_x + panel_width, panel_y + panel_height),
            (100, 150, 200),
            2
        )
        
        cv2.putText(
            overlay,
            "🏛️  工业遗产列表 (按1-6选择)",
            (panel_x, panel_y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (100, 150, 200),
            1
        )
        
        for i, (key, landmark) in enumerate(landmark_items):
            text_y = panel_y + 40 + i * 28
            
            is_current = (self.current_landmark and 
                         self.current_landmark.landmark_id == landmark.landmark_id)
            
            if is_current:
                cv2.rectangle(
                    overlay,
                    (panel_x - 3, text_y - 5),
                    (panel_x + panel_width - 3, text_y + 20),
                    landmark.primary_color,
                    -1
                )
                text_color = (255, 255, 255)
            else:
                text_color = landmark.primary_color
            
            cv2.putText(
                overlay,
                f"[{i + 1}] {landmark.name}",
                (panel_x + 5, text_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                text_color,
                1 if not is_current else 2
            )
        
        alpha = 0.8
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def run(self):
        show_debug = True
        
        while self.is_running:
            success, img = self.cap.read()
            if not success:
                print("[摄像头] 无法读取画面")
                break
            
            img = cv2.flip(img, 1)
            
            img, detection = self.vision_engine.process_frame(img)
            
            if detection and detection.landmark:
                self.current_detection = detection
                self.current_landmark = detection.landmark
                
                features = {
                    'base_frequency': detection.landmark.base_frequency,
                    'glass_ratio': detection.glass_area_ratio,
                    'steel_density': detection.steel_density,
                    'brick_ratio': detection.brick_ratio,
                    'concrete_ratio': detection.concrete_ratio,
                    'harmonic_complexity': detection.landmark.harmonic_complexity,
                    'sound_preset': detection.landmark.sound_preset,
                    'landmark_name': detection.landmark.name,
                    'landmark_id': detection.landmark.landmark_id,
                    'confidence': detection.confidence,
                }
                
                self.current_parameters = self.sound_engine.update_building_features(features)
                
                self.gesture_engine.update_landmark_info(
                    detection.landmark.name,
                    detection.landmark.primary_color
                )
                
                self.gesture_engine.trigger_building_highlight(
                    bounding_box=detection.bounding_box,
                    landmark_name=detection.landmark.name,
                    confidence=detection.confidence,
                    color=detection.landmark.primary_color
                )
            
            img, interaction_info = self.gesture_engine.process_frame(img, draw_effects=True)
            
            if interaction_info.get('should_play_note', False):
                velocity = interaction_info.get('pluck_velocity', 0.5)
                pitch_offset = interaction_info.get('pitch_offset', 0.0)
                volume_mod = interaction_info.get('volume_modifier', 1.0)
                
                final_velocity = min(1.0, velocity * volume_mod)
                
                self._play_note(
                    velocity=final_velocity,
                    pitch_offset=pitch_offset
                )
            
            c_time = time.time()
            if self.p_time > 0:
                fps = 1.0 / (c_time - self.p_time)
                cv2.putText(
                    img,
                    f"FPS: {int(fps)}",
                    (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 100),
                    2
                )
            self.p_time = c_time
            
            if show_debug:
                img = self._draw_debug_info(img)
            
            img = self._draw_landmark_list(img)
            
            cv2.imshow("长春工业遗产空气吉他", img)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n[用户] 请求退出...")
                self.is_running = False
            
            elif ord('1') <= key <= ord('6'):
                index = key - ord('1')
                self._select_landmark_manual(index)
            
            elif key == ord('r'):
                print("\n[重置] 音色预设已重置")
                self.current_landmark = None
                self.current_parameters = None
                self.current_detection = None
                self.gesture_engine.update_landmark_info('', None)
            
            elif key == ord('d'):
                show_debug = not show_debug
                print(f"\n[UI] 调试信息: {'显示' if show_debug else '隐藏'}")
        
        self._cleanup()
    
    def _cleanup(self):
        print("\n正在清理资源...")
        
        self.cap.release()
        cv2.destroyAllWindows()
        
        pygame.mixer.quit()
        
        self.gesture_engine.release()
        
        print("\n" + "=" * 80)
        print("    演奏统计")
        print("=" * 80)
        
        if self.note_history:
            print(f"  总演奏音符数: {len(self.note_history)}")
            
            landmarks_played = {}
            for note in self.note_history:
                landmark = note.get('landmark', 'Unknown')
                landmarks_played[landmark] = landmarks_played.get(landmark, 0) + 1
            
            print(f"  演奏过的地标:")
            for landmark, count in landmarks_played.items():
                print(f"    • {landmark}: {count} 音符")
            
            avg_velocity = sum(n['velocity'] for n in self.note_history) / len(self.note_history)
            print(f"  平均力度: {avg_velocity:.2f}")
        else:
            print("  本次会话未演奏任何音符")
        
        print("\n程序已退出。")


def main():
    print("\n" + "=" * 80)
    print("    正在初始化长春工业遗产空气吉他系统...")
    print("=" * 80)
    
    try:
        app = IndustrialHeritageGuitar(
            width=1280,
            height=720,
            sample_rate=44100,
            use_yolo=False
        )
        
        app.run()
        
    except KeyboardInterrupt:
        print("\n\n[系统] 被用户中断")
    except Exception as e:
        print(f"\n[错误] {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
