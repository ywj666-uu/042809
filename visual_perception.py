import cv2
import numpy as np
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass, field
from collections import deque
import time


@dataclass
class BuildingLandmark:
    name: str
    landmark_id: str
    category: str
    era: str
    description: str
    
    primary_color: Tuple[int, int, int]
    secondary_color: Tuple[int, int, int]
    
    typical_height_ratio: float
    typical_width_ratio: float
    
    glass_area_ratio: float
    steel_density: float
    brick_ratio: float
    concrete_ratio: float
    
    sound_preset: str
    base_frequency: float
    harmonic_complexity: float


@dataclass
class DetectionResult:
    landmark: Optional[BuildingLandmark]
    confidence: float
    
    bounding_box: Tuple[int, int, int, int]
    center: Tuple[int, int]
    
    contour_points: List[Tuple[int, int]]
    contour_area: float
    
    glass_area_ratio: float
    steel_density: float
    brick_ratio: float
    concrete_ratio: float
    
    aspect_ratio: float
    height_ratio: float
    width_ratio: float
    
    dominant_colors: List[Tuple[int, int, int]]
    texture_features: Dict[str, float]
    
    timestamp: float


CHANGCHUN_INDUSTRIAL_LANDMARKS = {
    'first_auto_factory': BuildingLandmark(
        name='第一汽车制造厂',
        landmark_id='first_auto_factory',
        category='industrial',
        era='1950s',
        description='新中国汽车工业的摇篮，苏式工业建筑风格',
        
        primary_color=(80, 80, 100),
        secondary_color=(180, 160, 140),
        
        typical_height_ratio=0.6,
        typical_width_ratio=0.8,
        
        glass_area_ratio=0.15,
        steel_density=0.7,
        brick_ratio=0.4,
        concrete_ratio=0.8,
        
        sound_preset='factory_beat',
        base_frequency=55.0,
        harmonic_complexity=0.8
    ),
    
    'manchurian_film_studio': BuildingLandmark(
        name='伪满映画协会',
        landmark_id='manchurian_film_studio',
        category='cultural_industrial',
        era='1930s',
        description='东亚最大的电影制片厂，殖民时期建筑风格',
        
        primary_color=(120, 100, 80),
        secondary_color=(200, 180, 160),
        
        typical_height_ratio=0.5,
        typical_width_ratio=0.9,
        
        glass_area_ratio=0.25,
        steel_density=0.5,
        brick_ratio=0.6,
        concrete_ratio=0.5,
        
        sound_preset='cinema_ambient',
        base_frequency=65.41,
        harmonic_complexity=0.6
    ),
    
    'manchu_palace': BuildingLandmark(
        name='伪满皇宫',
        landmark_id='manchu_palace',
        category='historical',
        era='1930s',
        description='溥仪傀儡政权的宫殿，中西合璧建筑风格',
        
        primary_color=(180, 140, 80),
        secondary_color=(60, 80, 60),
        
        typical_height_ratio=0.4,
        typical_width_ratio=0.7,
        
        glass_area_ratio=0.1,
        steel_density=0.2,
        brick_ratio=0.7,
        concrete_ratio=0.1,
        
        sound_preset='palace_resonance',
        base_frequency=44.0,
        harmonic_complexity=0.9
    ),
    
    'eight_departments': BuildingLandmark(
        name='伪满八大部',
        landmark_id='eight_departments',
        category='government',
        era='1930s',
        description='殖民时期政府建筑群，兴亚式建筑风格',
        
        primary_color=(100, 90, 110),
        secondary_color=(160, 150, 140),
        
        typical_height_ratio=0.55,
        typical_width_ratio=0.85,
        
        glass_area_ratio=0.2,
        steel_density=0.4,
        brick_ratio=0.5,
        concrete_ratio=0.6,
        
        sound_preset='government_organ',
        base_frequency=49.0,
        harmonic_complexity=0.7
    ),
    
    'changchun_station': BuildingLandmark(
        name='长春站',
        landmark_id='changchun_station',
        category='transportation',
        era='1900s',
        description='百年历史的火车站，俄式与现代风格融合',
        
        primary_color=(140, 130, 120),
        secondary_color=(180, 180, 180),
        
        typical_height_ratio=0.45,
        typical_width_ratio=0.95,
        
        glass_area_ratio=0.35,
        steel_density=0.6,
        brick_ratio=0.3,
        concrete_ratio=0.7,
        
        sound_preset='station_industrial',
        base_frequency=73.42,
        harmonic_complexity=0.75
    ),
    
    'film_studio_new': BuildingLandmark(
        name='长影旧址博物馆',
        landmark_id='film_studio_new',
        category='cultural',
        era='1940s',
        description='新中国电影的摇篮，红色电影工业遗产',
        
        primary_color=(160, 60, 60),
        secondary_color=(60, 60, 80),
        
        typical_height_ratio=0.5,
        typical_width_ratio=0.75,
        
        glass_area_ratio=0.2,
        steel_density=0.45,
        brick_ratio=0.55,
        concrete_ratio=0.5,
        
        sound_preset='cinema_dramatic',
        base_frequency=82.41,
        harmonic_complexity=0.85
    ),
}


class YOLOv10Integrator:
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.5,
        input_size: Tuple[int, int] = (640, 640)
    ):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.input_size = input_size
        
        self.model = None
        self.model_available = False
        
        self.class_names = list(CHANGCHUN_INDUSTRIAL_LANDMARKS.keys())
        self.class_to_landmark = {
            i: name for i, name in enumerate(self.class_names)
        }
        
        self.simulation_mode = True
        self._init_model()
    
    def _init_model(self):
        try:
            from ultralytics import YOLO
            
            if self.model_path:
                self.model = YOLO(self.model_path)
                self.model_available = True
                self.simulation_mode = False
                print(f"[视觉感知] YOLOv10模型加载成功: {self.model_path}")
            else:
                print("[视觉感知] 未提供模型路径，使用模拟模式")
                self.simulation_mode = True
                
        except ImportError:
            print("[视觉感知] ultralytics库未安装，使用模拟模式")
            self.simulation_mode = True
        except Exception as e:
            print(f"[视觉感知] 模型加载失败: {e}，使用模拟模式")
            self.simulation_mode = True
    
    def detect(
        self,
        img: np.ndarray
    ) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
        if self.simulation_mode:
            return self._simulate_detection(img)
        
        if not self.model_available:
            return []
        
        try:
            results = self.model(img, verbose=False)
            detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        confidence = float(box.conf[0])
                        if confidence >= self.confidence_threshold:
                            class_idx = int(box.cls[0])
                            class_name = self.class_to_landmark.get(
                                class_idx, 
                                list(CHANGCHUN_INDUSTRIAL_LANDMARKS.keys())[0]
                            )
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            detections.append((class_name, confidence, (x1, y1, x2, y2)))
            
            return detections
            
        except Exception as e:
            print(f"[视觉感知] 检测失败: {e}")
            return self._simulate_detection(img)
    
    def _simulate_detection(
        self,
        img: np.ndarray
    ) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
        h, w = img.shape[:2]
        
        detections = []
        
        if np.random.random() > 0.3:
            landmark_key = np.random.choice(list(CHANGCHUN_INDUSTRIAL_LANDMARKS.keys()))
            confidence = 0.7 + 0.3 * np.random.random()
            
            x1 = int(w * 0.1 + np.random.random() * w * 0.2)
            y1 = int(h * 0.1 + np.random.random() * h * 0.2)
            x2 = int(w * 0.6 + np.random.random() * w * 0.3)
            y2 = int(h * 0.6 + np.random.random() * h * 0.3)
            
            detections.append((landmark_key, confidence, (x1, y1, x2, y2)))
        
        return detections


class BuildingFeatureExtractor:
    def __init__(self):
        self.history: deque = deque(maxlen=30)
    
    def extract_features(
        self,
        img: np.ndarray,
        bounding_box: Tuple[int, int, int, int]
    ) -> Dict[str, Any]:
        x1, y1, x2, y2 = bounding_box
        
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
        
        if x1 >= x2 or y1 >= y2:
            return self._empty_features()
        
        roi = img[y1:y2, x1:x2]
        
        glass_ratio = self._estimate_glass_area(roi)
        steel_density = self._estimate_steel_density(roi)
        brick_ratio = self._estimate_brick_ratio(roi)
        concrete_ratio = self._estimate_concrete_ratio(roi)
        
        aspect_ratio = (x2 - x1) / max(1, y2 - y1)
        height_ratio = (y2 - y1) / max(1, img.shape[0])
        width_ratio = (x2 - x1) / max(1, img.shape[1])
        
        dominant_colors = self._extract_dominant_colors(roi)
        
        texture_features = self._extract_texture_features(roi)
        
        contours = self._extract_contours(roi, x1, y1)
        
        features = {
            'glass_area_ratio': glass_ratio,
            'steel_density': steel_density,
            'brick_ratio': brick_ratio,
            'concrete_ratio': concrete_ratio,
            'aspect_ratio': aspect_ratio,
            'height_ratio': height_ratio,
            'width_ratio': width_ratio,
            'dominant_colors': dominant_colors,
            'texture_features': texture_features,
            'contours': contours,
            'contour_area': (x2 - x1) * (y2 - y1),
            'bounding_box': bounding_box,
            'center': ((x1 + x2) // 2, (y1 + y2) // 2),
        }
        
        self.history.append(features)
        
        return features
    
    def _estimate_glass_area(self, roi: np.ndarray) -> float:
        try:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            lower_glass = np.array([90, 20, 50])
            upper_glass = np.array([130, 150, 255])
            
            glass_mask = cv2.inRange(hsv, lower_glass, upper_glass)
            
            lower_bright = np.array([0, 0, 180])
            upper_bright = np.array([180, 50, 255])
            bright_mask = cv2.inRange(hsv, lower_bright, upper_bright)
            
            glass_ratio = (np.sum(glass_mask > 0) + np.sum(bright_mask > 0) * 0.5) / (roi.shape[0] * roi.shape[1])
            
            return min(1.0, max(0.0, glass_ratio))
            
        except:
            return 0.2
    
    def _estimate_steel_density(self, roi: np.ndarray) -> float:
        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            edges = cv2.Canny(gray, 50, 150)
            
            lines = cv2.HoughLinesP(
                edges, 1, np.pi / 180, 
                threshold=50, minLineLength=30, maxLineGap=10
            )
            
            line_count = 0
            if lines is not None:
                line_count = len(lines)
            
            density = line_count / (roi.shape[0] * roi.shape[1] / 1000)
            
            return min(1.0, max(0.0, density * 0.1))
            
        except:
            return 0.5
    
    def _estimate_brick_ratio(self, roi: np.ndarray) -> float:
        try:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            lower_brick1 = np.array([0, 30, 50])
            upper_brick1 = np.array([20, 150, 200])
            lower_brick2 = np.array([160, 30, 50])
            upper_brick2 = np.array([180, 150, 200])
            
            brick_mask1 = cv2.inRange(hsv, lower_brick1, upper_brick1)
            brick_mask2 = cv2.inRange(hsv, lower_brick2, upper_brick2)
            brick_mask = cv2.bitwise_or(brick_mask1, brick_mask2)
            
            brick_ratio = np.sum(brick_mask > 0) / (roi.shape[0] * roi.shape[1])
            
            return min(1.0, max(0.0, brick_ratio))
            
        except:
            return 0.4
    
    def _estimate_concrete_ratio(self, roi: np.ndarray) -> float:
        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            lower_gray = 80
            upper_gray = 180
            
            concrete_mask = cv2.inRange(gray, lower_gray, upper_gray)
            
            concrete_ratio = np.sum(concrete_mask > 0) / (roi.shape[0] * roi.shape[1])
            
            return min(1.0, max(0.0, concrete_ratio))
            
        except:
            return 0.6
    
    def _extract_dominant_colors(self, roi: np.ndarray, num_colors: int = 3) -> List[Tuple[int, int, int]]:
        try:
            pixels = roi.reshape(-1, 3).astype(np.float32)
            
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
            _, labels, centers = cv2.kmeans(
                pixels, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
            )
            
            counts = np.bincount(labels.flatten())
            sorted_indices = np.argsort(counts)[::-1]
            
            dominant_colors = [
                tuple(map(int, centers[i]))
                for i in sorted_indices
            ]
            
            return dominant_colors
            
        except:
            return [(100, 100, 100), (150, 150, 150), (80, 80, 80)]
    
    def _extract_texture_features(self, roi: np.ndarray) -> Dict[str, float]:
        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            variance = laplacian.var()
            
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            magnitude = np.sqrt(gx**2 + gy**2)
            edge_density = np.mean(magnitude)
            
            return {
                'variance': min(1.0, variance / 1000.0),
                'edge_density': min(1.0, edge_density / 100.0),
                'contrast': np.std(gray) / 255.0,
            }
            
        except:
            return {
                'variance': 0.5,
                'edge_density': 0.5,
                'contrast': 0.5,
            }
    
    def _extract_contours(
        self, 
        roi: np.ndarray, 
        offset_x: int, 
        offset_y: int
    ) -> List[Tuple[int, int]]:
        try:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edged = cv2.Canny(blurred, 50, 150)
            
            contours, _ = cv2.findContours(
                edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            points = []
            for contour in contours:
                for point in contour:
                    x, y = point[0]
                    points.append((int(x + offset_x), int(y + offset_y)))
            
            return points[:500]
            
        except:
            return []
    
    def _empty_features(self) -> Dict[str, Any]:
        return {
            'glass_area_ratio': 0.2,
            'steel_density': 0.5,
            'brick_ratio': 0.4,
            'concrete_ratio': 0.6,
            'aspect_ratio': 1.0,
            'height_ratio': 0.5,
            'width_ratio': 0.5,
            'dominant_colors': [(100, 100, 100)],
            'texture_features': {'variance': 0.5, 'edge_density': 0.5, 'contrast': 0.5},
            'contours': [],
            'contour_area': 0,
            'bounding_box': (0, 0, 0, 0),
            'center': (0, 0),
        }
    
    def get_smoothed_features(self) -> Dict[str, Any]:
        if not self.history:
            return self._empty_features()
        
        latest = self.history[-1]
        return latest


class VisualPerceptionEngine:
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.5
    ):
        self.detector = YOLOv10Integrator(
            model_path=model_path,
            confidence_threshold=confidence_threshold
        )
        self.feature_extractor = BuildingFeatureExtractor()
        
        self.current_detection: Optional[DetectionResult] = None
        self.current_landmark: Optional[BuildingLandmark] = None
        
        self.detection_history: deque = deque(maxlen=10)
        self.is_running = True
        
        self._landmark_match_cache: Dict[str, float] = {}
    
    def process_frame(self, img: np.ndarray) -> Tuple[np.ndarray, Optional[DetectionResult]]:
        detections = self.detector.detect(img)
        
        best_detection = None
        best_confidence = 0
        
        for landmark_key, confidence, bbox in detections:
            if confidence > best_confidence:
                best_confidence = confidence
                best_detection = (landmark_key, confidence, bbox)
        
        if best_detection:
            landmark_key, confidence, bbox = best_detection
            
            landmark = CHANGCHUN_INDUSTRIAL_LANDMARKS.get(landmark_key)
            
            if landmark:
                features = self.feature_extractor.extract_features(img, bbox)
                
                match_score = self._match_landmark_features(landmark, features)
                
                adjusted_confidence = confidence * (0.5 + 0.5 * match_score)
                
                detection = DetectionResult(
                    landmark=landmark,
                    confidence=adjusted_confidence,
                    bounding_box=bbox,
                    center=features['center'],
                    contour_points=features['contours'],
                    contour_area=features['contour_area'],
                    glass_area_ratio=features['glass_area_ratio'],
                    steel_density=features['steel_density'],
                    brick_ratio=features['brick_ratio'],
                    concrete_ratio=features['concrete_ratio'],
                    aspect_ratio=features['aspect_ratio'],
                    height_ratio=features['height_ratio'],
                    width_ratio=features['width_ratio'],
                    dominant_colors=features['dominant_colors'],
                    texture_features=features['texture_features'],
                    timestamp=time.time()
                )
                
                self.current_detection = detection
                self.current_landmark = landmark
                self.detection_history.append(detection)
                
                img = self._draw_detection_overlay(img, detection)
                
                return img, detection
        
        self.current_detection = None
        self.current_landmark = None
        
        return img, None
    
    def _match_landmark_features(
        self,
        landmark: BuildingLandmark,
        features: Dict[str, Any]
    ) -> float:
        match_score = 0.0
        match_count = 0
        
        score = 1.0 - abs(landmark.glass_area_ratio - features['glass_area_ratio'])
        match_score += score * 0.2
        match_count += 1
        
        score = 1.0 - abs(landmark.steel_density - features['steel_density'])
        match_score += score * 0.25
        match_count += 1
        
        score = 1.0 - abs(landmark.brick_ratio - features['brick_ratio'])
        match_score += score * 0.2
        match_count += 1
        
        score = 1.0 - abs(landmark.typical_height_ratio - features['height_ratio'])
        match_score += score * 0.15
        match_count += 1
        
        score = 1.0 - abs(landmark.typical_width_ratio - features['width_ratio'])
        match_score += score * 0.1
        match_count += 1
        
        if features['dominant_colors']:
            main_color = features['dominant_colors'][0]
            landmark_color = np.array(landmark.primary_color)
            detected_color = np.array(main_color)
            
            color_distance = np.sqrt(np.sum((landmark_color - detected_color) ** 2))
            color_score = 1.0 - (color_distance / 441.67)
            match_score += max(0.0, color_score) * 0.1
            match_count += 1
        
        return match_score / max(1, match_count)
    
    def _draw_detection_overlay(
        self,
        img: np.ndarray,
        detection: DetectionResult
    ) -> np.ndarray:
        import cv2
        
        x1, y1, x2, y2 = detection.bounding_box
        
        if detection.landmark:
            color = detection.landmark.primary_color
        else:
            color = (0, 255, 0)
        
        overlay = img.copy()
        
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        
        label = f"{detection.landmark.name if detection.landmark else 'Unknown'}: {detection.confidence:.2f}"
        cv2.putText(
            overlay, label, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )
        
        info_text = (
            f"玻璃: {detection.glass_area_ratio:.1%} | "
            f"钢架: {detection.steel_density:.1%} | "
            f"砖墙: {detection.brick_ratio:.1%}"
        )
        cv2.putText(
            overlay, info_text, (x1, y2 + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
        
        if detection.landmark:
            preset_text = f"音色预设: {detection.landmark.sound_preset}"
            cv2.putText(
                overlay, preset_text, (x1, y2 + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, detection.landmark.secondary_color, 1
            )
        
        alpha = 0.8
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def get_current_landmark(self) -> Optional[BuildingLandmark]:
        return self.current_landmark
    
    def get_current_detection(self) -> Optional[DetectionResult]:
        return self.current_detection
    
    def get_features_for_sound(self) -> Dict[str, Any]:
        if not self.current_detection or not self.current_landmark:
            return {
                'base_frequency': 55.0,
                'glass_ratio': 0.2,
                'steel_density': 0.5,
                'brick_ratio': 0.4,
                'concrete_ratio': 0.6,
                'harmonic_complexity': 0.7,
                'sound_preset': 'default',
                'landmark_name': 'None',
                'landmark_id': 'none',
            }
        
        d = self.current_detection
        l = self.current_landmark
        
        return {
            'base_frequency': l.base_frequency,
            'glass_ratio': d.glass_area_ratio,
            'steel_density': d.steel_density,
            'brick_ratio': d.brick_ratio,
            'concrete_ratio': d.concrete_ratio,
            'harmonic_complexity': l.harmonic_complexity,
            'sound_preset': l.sound_preset,
            'landmark_name': l.name,
            'landmark_id': l.landmark_id,
            'confidence': d.confidence,
        }
