import socket
import threading
import json
import time
import struct
from typing import Dict, Tuple, Optional, List, Any, Callable
from dataclasses import dataclass, asdict
from collections import deque
import uuid


@dataclass
class PerformanceData:
    player_id: str
    player_name: str
    timestamp: float
    
    left_hand_x: float
    left_hand_y: float
    right_hand_x: float
    right_hand_y: float
    
    pluck_velocity: float
    string_index: int
    fret_number: int
    frequency: float
    note_name: str
    
    expression: str
    distortion: float
    reverb: float
    brightness: float
    
    landmark_sound: Optional[str]
    
    sequence_number: int


@dataclass
class RemotePlayer:
    player_id: str
    player_name: str
    last_seen: float
    latency: float
    is_active: bool
    color: Tuple[int, int, int]


class CollaborationManager:
    def __init__(self):
        self.local_player_id = str(uuid.uuid4())[:8]
        self.local_player_name = f"玩家_{self.local_player_id}"
        
        self.remote_players: Dict[str, RemotePlayer] = {}
        self.received_data: deque = deque(maxlen=100)
        
        self.is_server = False
        self.is_connected = False
        
        self.server_socket: Optional[socket.socket] = None
        self.client_sockets: Dict[str, socket.socket] = {}
        
        self.server_thread: Optional[threading.Thread] = None
        self.client_thread: Optional[threading.Thread] = None
        
        self.is_running = False
        self.lock = threading.Lock()
        
        self.sequence_number = 0
        
        self.on_performance_received: Optional[Callable[[PerformanceData], None]] = None
        self.on_player_connected: Optional[Callable[[RemotePlayer], None]] = None
        self.on_player_disconnected: Optional[Callable[[str], None]] = None
        
        self.colors = [
            (255, 100, 100),
            (100, 255, 100),
            (100, 100, 255),
            (255, 255, 100),
            (255, 100, 255),
            (100, 255, 255),
        ]
        self.color_index = 0
        
        self.stats = {
            'packets_sent': 0,
            'packets_received': 0,
            'bytes_sent': 0,
            'bytes_received': 0,
            'average_latency': 0.0
        }
        
        self.use_5g_optimization = True
        self.packet_size = 1024
    
    def start_server(self, port: int = 8765) -> bool:
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            
            if self.use_5g_optimization:
                self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            
            self.server_socket.bind(('0.0.0.0', port))
            self.server_socket.listen(5)
            self.server_socket.settimeout(1.0)
            
            self.is_server = True
            self.is_running = True
            self.is_connected = True
            
            self.server_thread = threading.Thread(target=self._server_loop, args=(port,), daemon=True)
            self.server_thread.start()
            
            print(f"[协奏模式] 服务器已启动，端口: {port}")
            print(f"[协奏模式] 本地玩家ID: {self.local_player_id}")
            return True
            
        except Exception as e:
            print(f"[协奏模式] 启动服务器失败: {e}")
            return False
    
    def connect_to_server(self, host: str, port: int = 8765) -> bool:
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            
            if self.use_5g_optimization:
                self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            
            self.server_socket.settimeout(5.0)
            self.server_socket.connect((host, port))
            self.server_socket.settimeout(0.1)
            
            self.is_server = False
            self.is_running = True
            self.is_connected = True
            
            self.client_thread = threading.Thread(target=self._client_loop, daemon=True)
            self.client_thread.start()
            
            self._send_hello()
            
            print(f"[协奏模式] 已连接到服务器: {host}:{port}")
            print(f"[协奏模式] 本地玩家ID: {self.local_player_id}")
            return True
            
        except Exception as e:
            print(f"[协奏模式] 连接服务器失败: {e}")
            return False
    
    def _server_loop(self, port: int):
        print(f"[协奏模式] 服务器监听端口 {port}...")
        
        while self.is_running:
            try:
                client_socket, address = self.server_socket.accept()
                client_socket.settimeout(0.1)
                
                if self.use_5g_optimization:
                    client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                
                client_id = str(uuid.uuid4())[:8]
                
                with self.lock:
                    self.client_sockets[client_id] = client_socket
                    
                    color = self.colors[self.color_index % len(self.colors)]
                    self.color_index += 1
                    
                    remote_player = RemotePlayer(
                        player_id=client_id,
                        player_name=f"远程_{client_id}",
                        last_seen=time.time(),
                        latency=0.0,
                        is_active=True,
                        color=color
                    )
                    self.remote_players[client_id] = remote_player
                
                print(f"[协奏模式] 新玩家连接: {client_id} @ {address}")
                
                if self.on_player_connected:
                    self.on_player_connected(remote_player)
                
                client_thread = threading.Thread(
                    target=self._handle_client,
                    args=(client_socket, client_id),
                    daemon=True
                )
                client_thread.start()
                
            except socket.timeout:
                continue
            except Exception as e:
                if self.is_running:
                    print(f"[协奏模式] 服务器错误: {e}")
    
    def _handle_client(self, client_socket: socket.socket, client_id: str):
        buffer = b''
        
        while self.is_running:
            try:
                data = client_socket.recv(self.packet_size)
                
                if not data:
                    break
                
                buffer += data
                
                while len(buffer) >= 4:
                    packet_length = struct.unpack('!I', buffer[:4])[0]
                    
                    if len(buffer) >= 4 + packet_length:
                        packet_data = buffer[4:4 + packet_length]
                        buffer = buffer[4 + packet_length:]
                        
                        self._process_packet(packet_data, client_id)
                    else:
                        break
                        
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[协奏模式] 处理客户端错误: {e}")
                break
        
        with self.lock:
            if client_id in self.client_sockets:
                self.client_sockets[client_id].close()
                del self.client_sockets[client_id]
            
            if client_id in self.remote_players:
                del self.remote_players[client_id]
        
        print(f"[协奏模式] 玩家断开连接: {client_id}")
        
        if self.on_player_disconnected:
            self.on_player_disconnected(client_id)
    
    def _client_loop(self):
        buffer = b''
        
        while self.is_running:
            try:
                data = self.server_socket.recv(self.packet_size)
                
                if not data:
                    break
                
                buffer += data
                
                while len(buffer) >= 4:
                    packet_length = struct.unpack('!I', buffer[:4])[0]
                    
                    if len(buffer) >= 4 + packet_length:
                        packet_data = buffer[4:4 + packet_length]
                        buffer = buffer[4 + packet_length:]
                        
                        self._process_packet(packet_data, 'server')
                    else:
                        break
                        
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[协奏模式] 客户端错误: {e}")
                break
        
        self.is_connected = False
        print("[协奏模式] 与服务器断开连接")
    
    def _process_packet(self, data: bytes, sender_id: str):
        try:
            message = json.loads(data.decode('utf-8'))
            
            msg_type = message.get('type', 'unknown')
            
            if msg_type == 'hello':
                self._handle_hello(message, sender_id)
            
            elif msg_type == 'performance':
                self._handle_performance(message, sender_id)
            
            elif msg_type == 'ping':
                self._handle_ping(message, sender_id)
            
            elif msg_type == 'pong':
                self._handle_pong(message, sender_id)
            
            with self.lock:
                self.stats['packets_received'] += 1
                self.stats['bytes_received'] += len(data)
                
        except Exception as e:
            print(f"[协奏模式] 解析数据包错误: {e}")
    
    def _send_hello(self):
        message = {
            'type': 'hello',
            'player_id': self.local_player_id,
            'player_name': self.local_player_name,
            'timestamp': time.time()
        }
        self._broadcast_message(message)
    
    def _handle_hello(self, message: dict, sender_id: str):
        player_name = message.get('player_name', f"未知_{sender_id}")
        player_id = message.get('player_id', sender_id)
        
        with self.lock:
            if player_id not in self.remote_players:
                color = self.colors[self.color_index % len(self.colors)]
                self.color_index += 1
                
                remote_player = RemotePlayer(
                    player_id=player_id,
                    player_name=player_name,
                    last_seen=time.time(),
                    latency=0.0,
                    is_active=True,
                    color=color
                )
                self.remote_players[player_id] = remote_player
                
                print(f"[协奏模式] 收到 Hello 消息: {player_name}")
                
                if self.on_player_connected:
                    self.on_player_connected(remote_player)
    
    def _handle_performance(self, message: dict, sender_id: str):
        try:
            perf_data = PerformanceData(
                player_id=message.get('player_id', sender_id),
                player_name=message.get('player_name', 'Unknown'),
                timestamp=message.get('timestamp', time.time()),
                
                left_hand_x=message.get('left_hand_x', 0.0),
                left_hand_y=message.get('left_hand_y', 0.0),
                right_hand_x=message.get('right_hand_x', 0.0),
                right_hand_y=message.get('right_hand_y', 0.0),
                
                pluck_velocity=message.get('pluck_velocity', 0.0),
                string_index=message.get('string_index', 0),
                fret_number=message.get('fret_number', 0),
                frequency=message.get('frequency', 0.0),
                note_name=message.get('note_name', ''),
                
                expression=message.get('expression', 'neutral'),
                distortion=message.get('distortion', 0.0),
                reverb=message.get('reverb', 0.0),
                brightness=message.get('brightness', 0.5),
                
                landmark_sound=message.get('landmark_sound'),
                sequence_number=message.get('sequence_number', 0)
            )
            
            with self.lock:
                self.received_data.append(perf_data)
                
                player_id = perf_data.player_id
                if player_id in self.remote_players:
                    self.remote_players[player_id].last_seen = time.time()
            
            if self.on_performance_received:
                self.on_performance_received(perf_data)
                
        except Exception as e:
            print(f"[协奏模式] 处理演奏数据错误: {e}")
    
    def _handle_ping(self, message: dict, sender_id: str):
        pong_message = {
            'type': 'pong',
            'player_id': self.local_player_id,
            'ping_timestamp': message.get('timestamp', time.time()),
            'timestamp': time.time()
        }
        self._send_to(pong_message, sender_id)
    
    def _handle_pong(self, message: dict, sender_id: str):
        ping_time = message.get('ping_timestamp', time.time())
        latency = (time.time() - ping_time) * 1000
        
        with self.lock:
            player_id = message.get('player_id', sender_id)
            if player_id in self.remote_players:
                current_latency = self.remote_players[player_id].latency
                if current_latency == 0:
                    self.remote_players[player_id].latency = latency
                else:
                    self.remote_players[player_id].latency = (
                        current_latency * 0.7 + latency * 0.3
                    )
    
    def send_performance_data(
        self,
        left_hand_pos: Tuple[float, float],
        right_hand_pos: Tuple[float, float],
        pluck_velocity: float,
        string_index: int,
        fret_number: int,
        frequency: float,
        note_name: str,
        expression: str = 'neutral',
        distortion: float = 0.1,
        reverb: float = 0.3,
        brightness: float = 0.5,
        landmark_sound: Optional[str] = None
    ) -> bool:
        if not self.is_connected:
            return False
        
        with self.lock:
            self.sequence_number += 1
            seq_num = self.sequence_number
        
        message = {
            'type': 'performance',
            'player_id': self.local_player_id,
            'player_name': self.local_player_name,
            'timestamp': time.time(),
            
            'left_hand_x': left_hand_pos[0],
            'left_hand_y': left_hand_pos[1],
            'right_hand_x': right_hand_pos[0],
            'right_hand_y': right_hand_pos[1],
            
            'pluck_velocity': pluck_velocity,
            'string_index': string_index,
            'fret_number': fret_number,
            'frequency': frequency,
            'note_name': note_name,
            
            'expression': expression,
            'distortion': distortion,
            'reverb': reverb,
            'brightness': brightness,
            
            'landmark_sound': landmark_sound,
            'sequence_number': seq_num
        }
        
        success = self._broadcast_message(message)
        
        if success:
            with self.lock:
                self.stats['packets_sent'] += 1
        
        return success
    
    def send_ping(self):
        if not self.is_connected:
            return
        
        message = {
            'type': 'ping',
            'player_id': self.local_player_id,
            'timestamp': time.time()
        }
        self._broadcast_message(message)
    
    def _broadcast_message(self, message: dict) -> bool:
        try:
            data = json.dumps(message).encode('utf-8')
            packet = struct.pack('!I', len(data)) + data
            
            with self.lock:
                if self.is_server:
                    for client_id, sock in list(self.client_sockets.items()):
                        try:
                            sock.sendall(packet)
                            self.stats['bytes_sent'] += len(packet)
                        except Exception as e:
                            print(f"[协奏模式] 发送到 {client_id} 失败: {e}")
                else:
                    if self.server_socket:
                        self.server_socket.sendall(packet)
                        self.stats['bytes_sent'] += len(packet)
            
            return True
            
        except Exception as e:
            print(f"[协奏模式] 广播消息失败: {e}")
            return False
    
    def _send_to(self, message: dict, target_id: str) -> bool:
        try:
            data = json.dumps(message).encode('utf-8')
            packet = struct.pack('!I', len(data)) + data
            
            with self.lock:
                if self.is_server and target_id in self.client_sockets:
                    self.client_sockets[target_id].sendall(packet)
                    self.stats['bytes_sent'] += len(packet)
                elif not self.is_server and self.server_socket:
                    self.server_socket.sendall(packet)
                    self.stats['bytes_sent'] += len(packet)
            
            return True
            
        except Exception as e:
            print(f"[协奏模式] 发送到 {target_id} 失败: {e}")
            return False
    
    def get_latest_performance(self, player_id: Optional[str] = None) -> Optional[PerformanceData]:
        with self.lock:
            if not self.received_data:
                return None
            
            if player_id:
                for data in reversed(self.received_data):
                    if data.player_id == player_id:
                        return data
                return None
            else:
                return self.received_data[-1]
    
    def get_all_players(self) -> Dict[str, RemotePlayer]:
        with self.lock:
            return {k: v for k, v in self.remote_players.items()}
    
    def get_stats(self) -> Dict[str, Any]:
        with self.lock:
            total_latency = 0.0
            count = 0
            for player in self.remote_players.values():
                if player.latency > 0:
                    total_latency += player.latency
                    count += 1
            
            if count > 0:
                self.stats['average_latency'] = total_latency / count
            
            return self.stats.copy()
    
    def disconnect(self):
        self.is_running = False
        
        with self.lock:
            for sock in self.client_sockets.values():
                try:
                    sock.close()
                except:
                    pass
            self.client_sockets.clear()
            
            if self.server_socket:
                try:
                    self.server_socket.close()
                except:
                    pass
                self.server_socket = None
        
        self.is_connected = False
        print("[协奏模式] 已断开所有连接")


class CollaborationVisualizer:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        
        self.panel_x = int(width * 0.7)
        self.panel_y = int(height * 0.7)
        self.panel_width = int(width * 0.28)
        self.panel_height = int(height * 0.25)
        
        self.guitar_area_x = int(width * 0.02)
        self.guitar_area_y = int(height * 0.55)
        self.guitar_area_width = int(width * 0.4)
        self.guitar_area_height = int(height * 0.4)
    
    def render(
        self,
        img,
        collab_manager: CollaborationManager,
        local_hand_pos: Optional[Dict[str, Tuple[float, float]]] = None
    ) -> np.ndarray:
        import cv2
        
        overlay = img.copy()
        
        players = collab_manager.get_all_players()
        stats = collab_manager.get_stats()
        is_connected = collab_manager.is_connected
        is_server = collab_manager.is_server
        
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
        
        mode_text = "服务器模式" if is_server else "客户端模式"
        status_text = "✓ 已连接" if is_connected else "✗ 未连接"
        
        cv2.putText(
            overlay,
            f"🎵 跨时空协奏 [{mode_text}] {status_text}",
            (self.panel_x + 10, self.panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            border_color,
            1
        )
        
        cv2.putText(
            overlay,
            f"本地玩家: {collab_manager.local_player_name}",
            (self.panel_x + 10, self.panel_y + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1
        )
        
        if players:
            player_y = self.panel_y + 65
            for i, (player_id, player) in enumerate(players.items()):
                if i >= 3:
                    break
                
                status = "活跃" if player.is_active else "断开"
                latency_text = f"{player.latency:.1f}ms" if player.latency > 0 else "N/A"
                
                cv2.putText(
                    overlay,
                    f"  {player.player_name}: {status} | {latency_text}",
                    (self.panel_x + 10, player_y + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    player.color,
                    1
                )
        else:
            cv2.putText(
                overlay,
                "  等待其他玩家连接...",
                (self.panel_x + 10, self.panel_y + 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (150, 150, 150),
                1
            )
        
        stats_y = self.panel_y + self.panel_height - 20
        cv2.putText(
            overlay,
            f"发送: {stats['packets_sent']} | 接收: {stats['packets_received']} | 延迟: {stats['average_latency']:.1f}ms",
            (self.panel_x + 10, stats_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (100, 150, 255),
            1
        )
        
        if is_connected and local_hand_pos:
            self._render_remote_hands(overlay, collab_manager)
        
        alpha = 0.8
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def _render_remote_hands(self, overlay, collab_manager: CollaborationManager):
        import cv2
        
        players = collab_manager.get_all_players()
        
        for player_id, player in players.items():
            latest = collab_manager.get_latest_performance(player_id)
            
            if latest:
                lx, ly = int(latest.left_hand_x), int(latest.left_hand_y)
                rx, ry = int(latest.right_hand_x), int(latest.right_hand_y)
                
                color = player.color
                
                cv2.circle(overlay, (lx, ly), 15, color, -1)
                cv2.circle(overlay, (lx, ly), 15, (255, 255, 255), 2)
                
                cv2.circle(overlay, (rx, ry), 12, color, -1)
                cv2.circle(overlay, (rx, ry), 12, (255, 255, 255), 2)
                
                cv2.putText(
                    overlay,
                    player.player_name,
                    (lx - 30, ly - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1
                )
