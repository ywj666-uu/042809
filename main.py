import cv2
import time
from hand_detector import HandDetector
from air_guitar import AirGuitar
from audio_player import AudioPlayer, GuitarSoundGenerator


def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)
    
    detector = HandDetector(min_detection_confidence=0.7, min_tracking_confidence=0.7)
    air_guitar = AirGuitar(width=1280, height=720)
    audio_player = AudioPlayer()
    sound_generator = GuitarSoundGenerator()
    
    p_time = 0
    current_note_info = None
    is_left_hand_detected = False
    is_right_hand_detected = False
    
    print("=" * 60)
    print("           空气吉他系统 - Air Guitar System")
    print("=" * 60)
    print("\n使用说明:")
    print("  1. 左手: 放在左侧吉他琴颈区域选择音高")
    print("  2. 右手: 在右侧拨弦区域上下摆动来拨弦")
    print("  3. 按 'q' 键退出程序")
    print("  4. 确保双手都在摄像头视野内\n")
    print("-" * 60)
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
            strum_detected, velocity = air_guitar.detect_strum(right_landmarks, current_time)
            
            if strum_detected and note_info:
                volume = 0.3 + velocity * 0.5
                frequency = note_info['frequency']
                
                string_idx = note_info['string']
                fret = note_info['fret']
                
                note_name = sound_generator.get_note_name(frequency, string_idx)
                
                print(f"[拨弦] 琴弦: {string_idx + 1} | 品: {fret} | 音符: {note_name} | 频率: {frequency:.1f}Hz | 力度: {volume:.2f}")
                
                audio_player.play_note(frequency, volume=volume, duration=0.8)
            
            img = air_guitar.draw_guitar_visual(img)
            
            img = air_guitar.draw_hand_feedback(
                img, 
                left_landmarks, 
                right_landmarks, 
                current_note_info
            )
            
            c_time = time.time()
            fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
            p_time = c_time
            
            cv2.putText(
                img,
                f"FPS: {int(fps)}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            hand_status = f"左手: {'检测到' if is_left_hand_detected else '未检测'} | 右手: {'检测到' if is_right_hand_detected else '未检测'}"
            cv2.putText(
                img,
                hand_status,
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0) if (is_left_hand_detected and is_right_hand_detected) else (0, 165, 255),
                2
            )
            
            instructions = [
                "左手: 琴颈区域选择音高",
                "右手: 拨弦区域上下摆动",
                "按 'q' 退出"
            ]
            
            y_offset = 720 - 80
            for i, text in enumerate(instructions):
                cv2.putText(
                    img,
                    text,
                    (10, y_offset + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (200, 200, 200),
                    1
                )
            
            cv2.imshow("Air Guitar - 空气吉他", img)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n用户请求退出...")
                break
    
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
