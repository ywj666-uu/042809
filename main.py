import cv2
import time
import numpy as np
from hand_detector import HandDetector
from air_guitar import AirGuitar
from audio_player import ExpressiveAudioPlayer, GuitarSoundGenerator
from signal_processing import ExpressionAnalyzer


def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)
    
    detector = HandDetector(min_detection_confidence=0.7, min_tracking_confidence=0.7)
    air_guitar = AirGuitar(width=1280, height=720)
    audio_player = ExpressiveAudioPlayer(sample_rate=44100, buffer_size=1024)
    sound_generator = GuitarSoundGenerator()
    expression_analyzer = ExpressionAnalyzer()
    
    p_time = 0
    current_note_info = None
    current_expression_info = None
    is_left_hand_detected = False
    is_right_hand_detected = False
    
    reverb_amount = 0.25
    distortion_amount = 0.0
    audio_player.set_reverb(reverb_amount)
    audio_player.set_distortion(distortion_amount)
    
    show_advanced_ui = True
    
    print("=" * 70)
    print("           空气吉他系统 (情感表达版) - Air Guitar System")
    print("=" * 70)
    print("\n🎸 核心功能:")
    print("  • 基于NumPy向量化的坐标滤波 (卡尔曼滤波)")
    print("  • 实时表情分析 (速度→音量/亮度/音色)")
    print("  • 高级音效处理 (混响/均衡器/压缩器)")
    print("\n🎮 使用说明:")
    print("  左手: 放在左侧吉他琴颈区域选择音高")
    print("  右手: 在右侧拨弦区域上下摆动来拨弦")
    print("        • 轻轻拨动 = 柔和音色 (低音量/低亮度)")
    print("        • 用力拨动 = 明亮音色 (高音量/高亮度)")
    print("  按键控制:")
    print("    'q' - 退出程序")
    print("    '1' - 减小混响 | '2' - 增大混响")
    print("    '3' - 减小失真 | '4' - 增大失真")
    print("    'h' - 显示/隐藏高级UI面板")
    print("\n💡 提示: 确保双手都在摄像头视野内以获得最佳体验!")
    print("-" * 70)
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
            
            current_time = time.time() * 1000
            strum_detected, normalized_velocity, expression_info = air_guitar.detect_strum(
                right_landmarks, current_time
            )
            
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
            
            img = air_guitar.draw_guitar_visual(img)
            
            img = air_guitar.draw_hand_feedback(
                img,
                left_landmarks,
                right_landmarks,
                current_note_info,
                current_expression_info
            )
            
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
                "力度: 轻轻拨 = 柔和 | 用力拨 = 明亮",
                "按 'q' 退出"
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
            
            cv2.imshow("Air Guitar - 空气吉他 (情感表达版)", img)
            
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
            elif key == ord('h'):
                show_advanced_ui = not show_advanced_ui
                print(f"[UI] 高级面板: {'显示' if show_advanced_ui else '隐藏'}")
    
    except KeyboardInterrupt:
        print("\n程序被中断...")
    
    finally:
        print("正在清理资源...")
        cap.release()
        cv2.destroyAllWindows()
        audio_player.quit()
        print("程序已退出。")


if __name__ == "__main__":
    main()
