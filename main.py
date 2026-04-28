import cv2
import time
import numpy as np
from hand_detector import HandDetector
from air_guitar import AirGuitar
from audio_player import ExpressiveAudioPlayer, GuitarSoundGenerator

from ar_sheet_music import ARSheetMusicRenderer, FretboardVisualizer
from emotion_facial import FacialEmotionDetector, EmotionVisualizer
from haptic_interface import HapticGloveInterface, HapticVisualizer, StringTensionSimulator
from city_sound_library import ChangchunLandmarkLibrary, LandmarkSoundVisualizer
from network_collaboration import CollaborationManager, CollaborationVisualizer


def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)
    
    detector = HandDetector(min_detection_confidence=0.7, min_tracking_confidence=0.7)
    air_guitar = AirGuitar(width=1280, height=720)
    audio_player = ExpressiveAudioPlayer(sample_rate=44100, buffer_size=1024)
    sound_generator = GuitarSoundGenerator()
    
    ar_renderer = ARSheetMusicRenderer(width=1280, height=720)
    fretboard_visualizer = FretboardVisualizer(width=1280, height=720)
    
    emotion_detector = FacialEmotionDetector()
    emotion_visualizer = EmotionVisualizer(width=1280, height=720)
    
    haptic_glove = HapticGloveInterface()
    haptic_visualizer = HapticVisualizer(width=1280, height=720)
    tension_simulator = StringTensionSimulator()
    
    landmark_library = ChangchunLandmarkLibrary(sample_rate=44100)
    landmark_visualizer = LandmarkSoundVisualizer(width=1280, height=720)
    
    collab_manager = CollaborationManager()
    collab_visualizer = CollaborationVisualizer(width=1280, height=720)
    
    haptic_glove.connect(simulate=True)
    
    p_time = 0
    current_note_info = None
    current_expression_info = None
    is_left_hand_detected = False
    is_right_hand_detected = False
    
    reverb_amount = 0.25
    distortion_amount = 0.0
    audio_player.set_reverb(reverb_amount)
    audio_player.set_distortion(distortion_amount)
    
    use_emotion_effects = True
    show_advanced_ui = True
    show_ar_notation = True
    
    landmark_names = list(ChangchunLandmarkLibrary.LANDMARKS.keys())
    landmark_name_map = {
        '1': 'manchu_palace',
        '2': 'changchun_film_studio',
        '3': 'eight_departments',
        '4': 'jingyue_tan',
        '5': 'changchun_station',
        '6': 'nanhua_gong',
        '7': 'cultural_square',
        '8': 'automobile_museum',
    }
    
    print("=" * 80)
    print("    空气吉他系统 v2.0 (增强版) - Advanced Air Guitar System")
    print("=" * 80)
    print("\n🎸 核心功能:")
    print("  • 基于NumPy向量化的坐标滤波 (卡尔曼滤波)")
    print("  • 实时表情分析 (速度→音量/亮度/音色)")
    print("  • 高级音效处理 (混响/均衡器/压缩器)")
    print("\n🌟 新增功能:")
    print("  [1] 智能曲谱投射 - AR式虚拟乐谱叠加与指板可视化")
    print("  [2] 情感音色映射 - 面部表情识别动态调整失真/混响参数")
    print("  [3] 虚实融合拨弦 - 触觉反馈接口框架 (模拟模式)")
    print("  [4] 城市地标音效库 - 长春特色地标采样音色 (按1-8触发)")
    print("  [5] 跨时空协奏模式 - 5G低延迟网络协奏框架 (按S/C启动)")
    print("\n🎮 使用说明:")
    print("  左手: 放在左侧吉他琴颈区域选择音高")
    print("  右手: 在右侧拨弦区域上下摆动来拨弦")
    print("        • 轻轻拨动 = 柔和音色 (低音量/低亮度)")
    print("        • 用力拨动 = 明亮音色 (高音量/高亮度)")
    print("\n⌨️  按键控制:")
    print("  'q' - 退出程序")
    print("  '1' - 减小混响 | '2' - 增大混响")
    print("  '3' - 减小失真 | '4' - 增大失真")
    print("  '5' - 伪满皇宫钟声 | '6' - 长影胶片声")
    print("  '7' - 八大部管风琴 | '8' - 净月潭自然音")
    print("  '9' - 长春站机械拍 | '0' - 南湖风吹叶声")
    print("  'h' - 显示/隐藏高级UI面板")
    print("  'e' - 启用/停用情感音色映射")
    print("  'a' - 显示/隐藏AR曲谱投射")
    print("  'S' - 启动协奏服务器 | 'C' - 连接协奏服务器")
    print("  'D' - 断开协奏连接 | 'p' - 发送延迟探测")
    print("\n💡 提示: 确保双手和面部都在摄像头视野内以获得最佳体验!")
    print("-" * 80)
    print("正在初始化...\n")
    
    try:
        while True:
            success, img = cap.read()
            if not success:
                print("无法读取摄像头画面")
                break
            
            img = cv2.flip(img, 1)
            
            img = detector.find_hands(img, draw=True)
            hands_info = detector.get_hands_info(img)
            
            left_hand = hands_info.get('Left', {})
            right_hand = hands_info.get('Right', {})
            
            left_landmarks = left_hand.get('landmarks', [])
            right_landmarks = right_hand.get('landmarks', [])
            
            is_left_hand_detected = len(left_landmarks) > 0
            is_right_hand_detected = len(right_landmarks) > 0
            
            pitch, note_info = air_guitar.calculate_pitch(left_landmarks)
            
            if note_info:
                current_note_info = note_info
                string_idx = note_info['string']
                fret = note_info['fret']
                ar_renderer.set_current_playing(note_info, string_idx, fret)
                fretboard_visualizer.set_active_note(string_idx, fret)
            
            current_time = time.time() * 1000
            strum_detected, normalized_velocity, expression_info = air_guitar.detect_strum(
                right_landmarks, current_time
            )
            
            img, emotion_state = emotion_detector.process_frame(img)
            
            if use_emotion_effects and emotion_state:
                emotion_effects = emotion_detector.get_current_effects()
                if emotion_effects['emotion'] != 'neutral':
                    emotion_distortion = emotion_effects['distortion']
                    emotion_reverb = emotion_effects['reverb']
                    
                    audio_player.set_distortion(max(distortion_amount, emotion_distortion))
                    audio_player.set_reverb(max(reverb_amount, emotion_reverb))
            
            if strum_detected and note_info:
                current_expression_info = expression_info
                
                frequency = note_info['frequency']
                string_idx = note_info['string']
                fret = note_info['fret']
                
                note_name = note_info.get('note_name', 'N/A')
                
                velocity = expression_info.get('velocity', 0.5)
                volume = expression_info.get('volume', 0.5)
                brightness = expression_info.get('brightness', 0.5)
                direction = expression_info.get('direction', 'none')
                raw_velocity = expression_info.get('raw_velocity', 0)
                
                intensity_label = "柔和" if velocity < 0.3 else "中等" if velocity < 0.7 else "强烈"
                
                print(
                    f"[拨弦] 琴弦:{string_idx + 1:2d} | 品:{fret:2d} | 音符:{note_name:5s} | "
                    f"频率:{frequency:7.1f}Hz | 力度:{intensity_label:4s} ({velocity:.2f}) | "
                    f"音量:{volume:.2f} | 亮度:{brightness:.2f} | 方向:{direction}"
                )
                
                result = audio_player.play_note_with_expression(
                    frequency=frequency,
                    velocity=normalized_velocity,
                    string_idx=string_idx,
                    fret=fret,
                    duration=1.5,
                    expression_params=expression_info
                )
                
                haptic_glove.trigger_pluck_feedback(
                    finger_index=1,
                    string_index=string_idx,
                    velocity=raw_velocity,
                    frequency=frequency
                )
                
                if collab_manager.is_connected:
                    left_pos = left_hand.get('wrist', (0.0, 0.0)) if is_left_hand_detected else (0.0, 0.0)
                    right_pos = right_hand.get('wrist', (0.0, 0.0)) if is_right_hand_detected else (0.0, 0.0)
                    
                    current_emotion = 'neutral'
                    current_distortion = distortion_amount
                    current_reverb = reverb_amount
                    current_brightness = 0.5
                    
                    if emotion_state:
                        current_emotion = emotion_state.emotion
                        current_distortion = emotion_state.distortion
                        current_reverb = emotion_state.reverb
                        current_brightness = emotion_state.brightness
                    
                    collab_manager.send_performance_data(
                        left_hand_pos=left_pos,
                        right_hand_pos=right_pos,
                        pluck_velocity=raw_velocity,
                        string_index=string_idx,
                        fret_number=fret,
                        frequency=frequency,
                        note_name=note_name,
                        expression=current_emotion,
                        distortion=current_distortion,
                        reverb=current_reverb,
                        brightness=current_brightness
                    )
            
            img = air_guitar.draw_guitar_visual(img)
            
            img = air_guitar.draw_hand_feedback(
                img,
                left_landmarks,
                right_landmarks,
                current_note_info,
                current_expression_info
            )
            
            if show_ar_notation:
                ar_renderer.update_notes_position()
                img = ar_renderer.render(img)
                img = fretboard_visualizer.render(img)
            
            img = emotion_visualizer.render(img, emotion_state)
            
            img = haptic_visualizer.render(img, haptic_glove)
            
            img = landmark_visualizer.render(img, landmark_library)
            
            local_hand_pos = None
            if is_left_hand_detected or is_right_hand_detected:
                local_hand_pos = {
                    'left': left_hand.get('wrist', (0, 0)),
                    'right': right_hand.get('wrist', (0, 0))
                }
            img = collab_visualizer.render(img, collab_manager, local_hand_pos)
            
            haptic_glove.update()
            
            c_time = time.time()
            fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
            p_time = c_time
            
            ui_x = 10
            ui_y = 30
            
            cv2.putText(
                img,
                f"FPS: {int(fps)}",
                (ui_x, ui_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            ui_y += 30
            
            hand_status = f"左手: {'检测到 ✓' if is_left_hand_detected else '未检测 ✗'} | 右手: {'检测到 ✓' if is_right_hand_detected else '未检测 ✗'}"
            hand_color = (0, 255, 0) if (is_left_hand_detected and is_right_hand_detected) else (0, 165, 255)
            cv2.putText(
                img,
                hand_status,
                (ui_x, ui_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                hand_color,
                1
            )
            ui_y += 25
            
            emotion_status = f"情感映射: {'启用' if use_emotion_effects else '禁用'}"
            emotion_color = (0, 255, 100) if use_emotion_effects else (150, 150, 150)
            cv2.putText(
                img,
                emotion_status,
                (ui_x, ui_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                emotion_color,
                1
            )
            ui_y += 25
            
            if show_advanced_ui:
                effect_panel_y = ui_y
                panel_height = 120
                panel_width = 280
                
                overlay = img.copy()
                cv2.rectangle(
                    overlay,
                    (ui_x - 5, effect_panel_y - 5),
                    (ui_x + panel_width, effect_panel_y + panel_height),
                    (30, 30, 30),
                    -1
                )
                alpha = 0.7
                cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
                
                cv2.putText(
                    img,
                    "🎵 音效控制面板",
                    (ui_x, effect_panel_y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 200, 100),
                    1
                )
                
                reverb_bar_width = int(reverb_amount * 150)
                cv2.putText(
                    img,
                    f"混响 (1/2):",
                    (ui_x, effect_panel_y + 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (200, 200, 200),
                    1
                )
                cv2.rectangle(img, (ui_x + 80, effect_panel_y + 35), (ui_x + 230, effect_panel_y + 50), (50, 50, 50), -1)
                cv2.rectangle(img, (ui_x + 80, effect_panel_y + 35), (ui_x + 80 + reverb_bar_width, effect_panel_y + 50), (100, 200, 255), -1)
                cv2.putText(img, f"{reverb_amount:.2f}", (ui_x + 235, effect_panel_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                dist_bar_width = int(distortion_amount * 150)
                cv2.putText(
                    img,
                    f"失真 (3/4):",
                    (ui_x, effect_panel_y + 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (200, 200, 200),
                    1
                )
                cv2.rectangle(img, (ui_x + 80, effect_panel_y + 65), (ui_x + 230, effect_panel_y + 80), (50, 50, 50), -1)
                cv2.rectangle(img, (ui_x + 80, effect_panel_y + 65), (ui_x + 80 + dist_bar_width, effect_panel_y + 80), (255, 100, 100), -1)
                cv2.putText(img, f"{distortion_amount:.2f}", (ui_x + 235, effect_panel_y + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                cv2.putText(
                    img,
                    "按 'h' 隐藏此面板",
                    (ui_x, effect_panel_y + 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (150, 150, 150),
                    1
                )
            
            bottom_y = 720 - 60
            instructions = [
                "左手: 琴颈区域选择音高 (绿色圆圈)",
                "右手: 拨弦区域上下摆动 (蓝色圆圈)",
                "按1-8触发地标音效 | S=服务器 C=连接 | q=退出",
            ]
            
            for i, text in enumerate(instructions):
                cv2.putText(
                    img,
                    text,
                    (10, bottom_y + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (180, 180, 180),
                    1
                )
            
            cv2.imshow("Air Guitar - 空气吉他 v2.0 (增强版)", img)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n用户请求退出...")
                break
            elif key == ord('1'):
                reverb_amount = max(0.0, reverb_amount - 0.1)
                audio_player.set_reverb(reverb_amount)
                print(f"[音效] 混响减小: {reverb_amount:.2f}")
            elif key == ord('2'):
                reverb_amount = min(1.0, reverb_amount + 0.1)
                audio_player.set_reverb(reverb_amount)
                print(f"[音效] 混响增大: {reverb_amount:.2f}")
            elif key == ord('3'):
                distortion_amount = max(0.0, distortion_amount - 0.1)
                audio_player.set_distortion(distortion_amount)
                print(f"[音效] 失真减小: {distortion_amount:.2f}")
            elif key == ord('4'):
                distortion_amount = min(1.0, distortion_amount + 0.1)
                audio_player.set_distortion(distortion_amount)
                print(f"[音效] 失真增大: {distortion_amount:.2f}")
            elif key == ord('5'):
                landmark_key = 'manchu_palace'
                wave, info = landmark_library.generate_sound(landmark_key)
                audio_player.play_wave(wave)
                landmark_visualizer.set_active_landmark(landmark_key)
                print(f"[地标音效] 播放: {info['landmark']} - {info['description']}")
            elif key == ord('6'):
                landmark_key = 'changchun_film_studio'
                wave, info = landmark_library.generate_sound(landmark_key)
                audio_player.play_wave(wave)
                landmark_visualizer.set_active_landmark(landmark_key)
                print(f"[地标音效] 播放: {info['landmark']} - {info['description']}")
            elif key == ord('7'):
                landmark_key = 'eight_departments'
                wave, info = landmark_library.generate_sound(landmark_key)
                audio_player.play_wave(wave)
                landmark_visualizer.set_active_landmark(landmark_key)
                print(f"[地标音效] 播放: {info['landmark']} - {info['description']}")
            elif key == ord('8'):
                landmark_key = 'jingyue_tan'
                wave, info = landmark_library.generate_sound(landmark_key)
                audio_player.play_wave(wave)
                landmark_visualizer.set_active_landmark(landmark_key)
                print(f"[地标音效] 播放: {info['landmark']} - {info['description']}")
            elif key == ord('9'):
                landmark_key = 'changchun_station'
                wave, info = landmark_library.generate_sound(landmark_key)
                audio_player.play_wave(wave)
                landmark_visualizer.set_active_landmark(landmark_key)
                print(f"[地标音效] 播放: {info['landmark']} - {info['description']}")
            elif key == ord('0'):
                landmark_key = 'nanhua_gong'
                wave, info = landmark_library.generate_sound(landmark_key)
                audio_player.play_wave(wave)
                landmark_visualizer.set_active_landmark(landmark_key)
                print(f"[地标音效] 播放: {info['landmark']} - {info['description']}")
            elif key == ord('h'):
                show_advanced_ui = not show_advanced_ui
                print(f"[UI] 高级面板: {'显示' if show_advanced_ui else '隐藏'}")
            elif key == ord('e'):
                use_emotion_effects = not use_emotion_effects
                print(f"[情感映射] 情感音色映射: {'启用' if use_emotion_effects else '禁用'}")
            elif key == ord('a'):
                show_ar_notation = not show_ar_notation
                ar_renderer.toggle_enabled()
                fretboard_visualizer.toggle_enabled()
                print(f"[AR曲谱] 曲谱投射: {'显示' if show_ar_notation else '隐藏'}")
            elif key == ord('S'):
                if not collab_manager.is_connected:
                    success = collab_manager.start_server(port=8765)
                    if success:
                        print("[协奏模式] 服务器已启动，等待其他玩家连接...")
                        print("[协奏模式] 其他玩家可按 'C' 连接到此服务器")
                else:
                    print("[协奏模式] 已经处于连接状态")
            elif key == ord('C'):
                if not collab_manager.is_connected:
                    print("[协奏模式] 请输入服务器IP地址 (例如: 192.168.1.100):")
                    print("[协奏模式] 提示: 在另一个终端中运行以下命令连接:")
                    print("  collab_manager.connect_to_server('192.168.1.100', 8765)")
                    print("[协奏模式] 当前使用本地回环地址测试 (127.0.0.1)")
                    success = collab_manager.connect_to_server('127.0.0.1', port=8765)
                    if success:
                        print("[协奏模式] 已连接到服务器!")
                else:
                    print("[协奏模式] 已经处于连接状态")
            elif key == ord('D'):
                collab_manager.disconnect()
                print("[协奏模式] 已断开所有协奏连接")
            elif key == ord('p'):
                if collab_manager.is_connected:
                    collab_manager.send_ping()
                    print("[协奏模式] 发送延迟探测...")
                else:
                    print("[协奏模式] 未连接，无法发送探测")
    
    except KeyboardInterrupt:
        print("\n程序被中断...")
    
    finally:
        print("正在清理资源...")
        cap.release()
        cv2.destroyAllWindows()
        audio_player.quit()
        emotion_detector.release()
        haptic_glove.disconnect()
        collab_manager.disconnect()
        print("程序已退出。")


if __name__ == "__main__":
    main()
