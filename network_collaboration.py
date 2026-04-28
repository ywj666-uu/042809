import socket
import threading
import json
import time
import struct
import math
import select
import queue
from typing import Dict, Tuple, Optional, List, Any, Callable, Union
from dataclasses import dataclass, asdict
from collections import deque
import uuid


class RobustJSONEncoder(json.JSONEncoder):
    def __init__(self, float_precision: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.float_precision = float_precision
    
    def default(self, obj: Any) -> Any:
        if isinstance(obj, float):
            return self._sanitize_float(obj)
        elif isinstance(obj, (int, str, bool, type(None))):
            return obj
        elif hasattr(obj, '__dict__'):
            return self._sanitize_dict(obj.__dict__)
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)
    
    def encode(self, obj: Any) -> str:
        sanitized = self._sanitize_value(obj)
        return super().encode(sanitized)
    
    def _sanitize_value(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return self._sanitize_dict(obj)
        elif isinstance(obj, list):
            return [self._sanitize_value(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._sanitize_value(item) for item in obj)
        elif isinstance(obj, float):
            return self._sanitize_float(obj)
        elif isinstance(obj, (np.ndarray, np.generic)):
            return self._sanitize_float(float(obj))
        else:
            return obj
    
    def _sanitize_dict(self, d: Dict) -> Dict:
        result = {}
        for key, value in d.items():
            try:
                json.dumps(key)
                safe_key = key
            except (TypeError, ValueError):
                safe_key = str(key)
            
            result[safe_key] = self._sanitize_value(value)
        
        return result
    
    def _sanitize_float(self, value: float) -> Union[float, None]:
        if value is None:
            return None
        
        try:
            float_value = float(value)
            
            if math.isnan(float_value):
                return None
            
            if math.isinf(float_value):
                return 0.0
            
            if math.isclose(float_value, 0.0, abs_tol=1e-10):
                return 0.0
            
            return round(float_value, self.float_precision)
            
        except (TypeError, ValueError):
            return None


def robust_json_dumps(obj: Any, float_precision: int = 3, **kwargs) -> str:
    encoder = RobustJSONEncoder(float_precision=float_precision, **kwargs)
    return encoder.encode(obj)


def robust_json_loads(s: str, default_value: Any = None) -> Any:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return default_value
    except TypeError:
        return default_value


import numpy as np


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
    
    def to_dict(self, float_precision: int = 3) -> Dict[str, Any]:
        raw_dict = asdict(self)
        encoder = RobustJSONEncoder(float_precision=float_precision)
        return encoder._sanitize_dict(raw_dict)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PerformanceData':
        def safe_float(value: Any, default: float = 0.0) -> float:
            if value is None:
                return default
            try:
                f = float(value)
                if math.isnan(f) or math.isinf(f):
                    return default
                return f
            except (TypeError, ValueError):
                return default
        
        def safe_int(value: Any, default: int = 0) -> int:
            if value is None:
                return default
            try:
                return int(value)
            except (TypeError, ValueError):
                return default
        
        return cls(
            player_id=str(data.get('player_id', 'unknown')),
            player_name=str(data.get('player_name', 'Unknown')),
            timestamp=safe_float(data.get('timestamp', time.time())),
            
            left_hand_x=safe_float(data.get('left_hand_x', 0.0)),
            left_hand_y=safe_float(data.get('left_hand_y', 0.0)),
            right_hand_x=safe_float(data.get('right_hand_x', 0.0)),
            right_hand_y=safe_float(data.get('right_hand_y', 0.0)),
            
            pluck_velocity=safe_float(data.get('pluck_velocity', 0.0)),
            string_index=safe_int(data.get('string_index', 0)),
            fret_number=safe_int(data.get('fret_number', 0)),
            frequency=safe_float(data.get('frequency', 0.0)),
            note_name=str(data.get('note_name', '')),
            
            expression=str(data.get('expression', 'neutral')),
            distortion=safe_float(data.get('distortion', 0.1)),
            reverb=safe_float(data.get('reverb', 0.3)),
            brightness=safe_float(data.get('brightness', 0.5)),
            
            landmark_sound=data.get('landmark_sound'),
            sequence_number=safe_int(data.get('sequence_number', 0))
        )


@dataclass
class RemotePlayer:
    player_id: str
    player_name: str
    last_seen: float
    latency: float
    is_active: bool
    color: Tuple[int, int, int]
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QueuedPacket:
    data: bytes
    target_id: Optional[str] = None
    broadcast: bool = True
    created_time: float = 0.0


class NonBlockingSender:
    def __init__(self, packet_size: int = 4096, queue_size: int = 1000):
        self.packet_size = packet_size
        self.send_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        
        self.is_running = False
        self.sender_thread: Optional[threading.Thread] = None
        
        self.lock = threading.Lock()
        
        self.server_socket: Optional[socket.socket] = None
        self.client_sockets: Dict[str, socket.socket] = {}
        self.is_server: bool = False
        
        self.stats = {
            'packets_sent': 0,
            'packets_dropped': 0,
            'bytes_sent': 0,
            'send_errors': 0
        }
    
    def configure(
        self,
        server_socket: Optional[socket.socket],
        client_sockets: Dict[str, socket.socket],
        is_server: bool
    ):
        with self.lock:
            self.server_socket = server_socket
            self.client_sockets = client_sockets.copy()
            self.is_server = is_server
    
    def update_client_sockets(self, client_sockets: Dict[str, socket.socket]):
        with self.lock:
            self.client_sockets = client_sockets.copy()
    
    def start(self):
        if self.is_running:
            return
        
        self.is_running = True
        self.sender_thread = threading.Thread(target=self._sender_loop, daemon=True)
        self.sender_thread.start()
    
    def stop(self):
        self.is_running = False
        if self.sender_thread and self.sender_thread.is_alive():
            self.sender_thread.join(timeout=2.0)
    
    def enqueue_packet(
        self,
        data: bytes,
        target_id: Optional[str] = None,
        broadcast: bool = True
    ) -> bool:
        try:
            packet = QueuedPacket(
                data=data,
                target_id=target_id,
                broadcast=broadcast,
                created_time=time.time()
            )
            self.send_queue.put_nowait(packet)
            return True
        except queue.Full:
            with self.lock:
                self.stats['packets_dropped'] += 1
            return False
    
    def _sender_loop(self):
        while self.is_running:
            try:
                packet = self.send_queue.get(timeout=0.1)
                self._send_packet(packet)
                self.send_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                with self.lock:
                    self.stats['send_errors'] += 1
    
    def _send_packet(self, packet: QueuedPacket):
        with self.lock:
            sockets_to_send: Dict[str, socket.socket] = {}
            
            if self.is_server:
                if packet.broadcast:
                    sockets_to_send = self.client_sockets.copy()
                elif packet.target_id and packet.target_id in self.client_sockets:
                    sockets_to_send = {packet.target_id: self.client_sockets[packet.target_id]}
            else:
                if self.server_socket:
                    sockets_to_send = {'server': self.server_socket}
        
        if not sockets_to_send:
            return
        
        for client_id, sock in sockets_to_send.items():
            try:
                self._non_blocking_send(sock, packet.data)
                
                with self.lock:
                    self.stats['packets_sent'] += 1
                    self.stats['bytes_sent'] += len(packet.data)
                    
            except Exception as e:
                with self.lock:
                    self.stats['send_errors'] += 1
    
    def _non_blocking_send(self, sock: socket.socket, data: bytes) -> bool:
        total_sent = 0
        data_length = len(data)
        
        while total_sent < data_length:
            try:
                readable, writable, exceptional = select.select(
                    [], [sock], [], 0.5
                )
                
                if not writable:
                    return False
                
                sent = sock.send(data[total_sent:])
                
                if sent == 0:
                    return False
                
                total_sent += sent
                
            except BlockingIOError:
                time.sleep(0.001)
                continue
            except Exception as e:
                return False
        
        return True
    
    def get_stats(self) -> Dict[str, int]:
        with self.lock:
            return self.stats.copy()
    
    def get_queue_size(self) -> int:
        return self.send_queue.qsize()


class CollaborationManager:
    def __init__(self, float_precision: int = 3):
        self.float_precision = float_precision
        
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
        
        self.non_blocking_sender = NonBlockingSender()
        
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
            'average_latency': 0.0,
            'packets_dropped': 0,
            'send_errors': 0,
            'parse_errors': 0
        }
        
        self.use_5g_optimization = True
        self.packet_size = 4096
    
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
            
            self.non_blocking_sender.configure(
                self.server_socket,
                self.client_sockets,
                self.is_server
            )
            self.non_blocking_sender.start()
            
            self.server_thread = threading.Thread(target=self._server_loop, args=(port,), daemon=True)
            self.server_thread.start()
            
            print(f"[协奏模式] 服务器已启动，端口: {port}")
            print(f"[协奏模式] 本地玩家ID: {self.local_player_id}")
            print(f"[协奏模式] 非阻塞发送线程已启动")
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
            
            self.non_blocking_sender.configure(
                self.server_socket,
                self.client_sockets,
                self.is_server
            )
            self.non_blocking_sender.start()
            
            self.client_thread = threading.Thread(target=self._client_loop, daemon=True)
            self.client_thread.start()
            
            self._send_hello()
            
            print(f"[协奏模式] 已连接到服务器: {host}:{port}")
            print(f"[协奏模式] 本地玩家ID: {self.local_player_id}")
            print(f"[协奏模式] 非阻塞发送线程已启动")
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
                    
                    self.non_blocking_sender.update_client_sockets(self.client_sockets)
                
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
                    
                    if packet_length > self.packet_size * 10:
                        buffer = buffer[4:]
                        with self.lock:
                            self.stats['parse_errors'] += 1
                        continue
                    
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
                try:
                    self.client_sockets[client_id].close()
                except:
                    pass
                del self.client_sockets[client_id]
            
            if client_id in self.remote_players:
                del self.remote_players[client_id]
            
            self.non_blocking_sender.update_client_sockets(self.client_sockets)
        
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
                    
                    if packet_length > self.packet_size * 10:
                        buffer = buffer[4:]
                        with self.lock:
                            self.stats['parse_errors'] += 1
                        continue
                    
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
            message = robust_json_loads(data.decode('utf-8'), default_value={})
            
            if not isinstance(message, dict):
                with self.lock:
                    self.stats['parse_errors'] += 1
                return
            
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
            with self.lock:
                self.stats['parse_errors'] += 1
            print(f"[协奏模式] 解析数据包错误: {e}")
    
    def _create_packet(self, message: Dict[str, Any]) -> bytes:
        try:
            json_str = robust_json_dumps(message, float_precision=self.float_precision)
            data = json_str.encode('utf-8')
            packet = struct.pack('!I', len(data)) + data
            return packet
        except Exception as e:
            print(f"[协奏模式] 创建数据包失败: {e}")
            return b''
    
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
            perf_data = PerformanceData.from_dict(message)
            
            with self.lock:
                self.received_data.append(perf_data)
                
                player_id = perf_data.player_id
                if player_id in self.remote_players:
                    self.remote_players[player_id].last_seen = time.time()
            
            if self.on_performance_received:
                self.on_performance_received(perf_data)
                
        except Exception as e:
            with self.lock:
                self.stats['parse_errors'] += 1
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
        
        packet = self._create_packet(message)
        
        if not packet:
            return False
        
        success = self.non_blocking_sender.enqueue_packet(packet, broadcast=True)
        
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
        
        packet = self._create_packet(message)
        if packet:
            self.non_blocking_sender.enqueue_packet(packet, broadcast=True)
    
    def _broadcast_message(self, message: dict) -> bool:
        packet = self._create_packet(message)
        
        if not packet:
            return False
        
        return self.non_blocking_sender.enqueue_packet(packet, broadcast=True)
    
    def _send_to(self, message: dict, target_id: str) -> bool:
        packet = self._create_packet(message)
        
        if not packet:
            return False
        
        return self.non_blocking_sender.enqueue_packet(packet, target_id=target_id, broadcast=False)
    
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
                self.stats['average_latency'] = round(total_latency / count, self.float_precision)
            
            sender_stats = self.non_blocking_sender.get_stats()
            self.stats['packets_dropped'] = sender_stats['packets_dropped']
            self.stats['send_errors'] = sender_stats['send_errors']
            self.stats['queue_size'] = self.non_blocking_sender.get_queue_size()
            
            return self.stats.copy()
    
    def disconnect(self):
        self.is_running = False
        
        self.non_blocking_sender.stop()
        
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
    def __init__(self, canvas_size: Optional[Tuple[int, int]] = None):
        self._canvas_width: int = 1280
        self._canvas_height: int = 720
        
        if canvas_size:
            self.set_canvas_size(canvas_size)
        
        self._relative_positions = {
            'panel_x': 0.70,
            'panel_y': 0.70,
            'panel_width': 0.28,
            'panel_height': 0.25,
        }
        
        self._text_sizes = {
            'title': 0.015,
            'normal': 0.012,
            'small': 0.009,
        }
        
        self._line_thicknesses = {
            'border': 2,
            'fill': -1,
        }
    
    def set_canvas_size(self, canvas_size: Tuple[int, int]):
        self._canvas_width = max(100, canvas_size[0])
        self._canvas_height = max(100, canvas_size[1])
    
    def _get_absolute(self, relative: float, dimension: str = 'width') -> int:
        if dimension == 'width':
            return int(relative * self._canvas_width)
        else:
            return int(relative * self._canvas_height)
    
    def _get_text_scale(self, text_type: str = 'normal') -> float:
        base_size = self._text_sizes.get(text_type, 0.012)
        reference_height = 720
        scale_factor = self._canvas_height / reference_height
        return base_size * scale_factor * 10
    
    def render(
        self,
        img,
        collab_manager: CollaborationManager,
        local_hand_pos: Optional[Dict[str, Tuple[float, float]]] = None,
        canvas_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        try:
            if canvas_size:
                self.set_canvas_size(canvas_size)
            
            h, w = img.shape[:2]
            if h != self._canvas_height or w != self._canvas_width:
                self.set_canvas_size((w, h))
            
            import cv2
            
            overlay = img.copy()
            
            players = collab_manager.get_all_players()
            stats = collab_manager.get_stats()
            is_connected = collab_manager.is_connected
            is_server = collab_manager.is_server
            
            panel_x = self._get_absolute(self._relative_positions['panel_x'], 'width')
            panel_y = self._get_absolute(self._relative_positions['panel_y'], 'height')
            panel_w = self._get_absolute(self._relative_positions['panel_width'], 'width')
            panel_h = self._get_absolute(self._relative_positions['panel_height'], 'height')
            
            title_scale = self._get_text_scale('title')
            normal_scale = self._get_text_scale('normal')
            small_scale = self._get_text_scale('small')
            
            line_spacing = int(self._canvas_height * 0.03)
            padding = int(self._canvas_width * 0.01)
            
            cv2.rectangle(
                overlay,
                (panel_x, panel_y),
                (panel_x + panel_w, panel_y + panel_h),
                (30, 30, 30),
                self._line_thicknesses['fill']
            )
            
            border_color = (0, 255, 100) if is_connected else (150, 150, 150)
            cv2.rectangle(
                overlay,
                (panel_x, panel_y),
                (panel_x + panel_w, panel_y + panel_h),
                border_color,
                self._line_thicknesses['border']
            )
            
            mode_text = "服务器模式" if is_server else "客户端模式"
            status_text = "✓ 已连接" if is_connected else "✗ 未连接"
            
            try:
                cv2.putText(
                    overlay,
                    f"🎵 跨时空协奏 [{mode_text}] {status_text}",
                    (panel_x + padding, panel_y + line_spacing),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    normal_scale,
                    border_color,
                    1
                )
                
                cv2.putText(
                    overlay,
                    f"本地玩家: {collab_manager.local_player_name}",
                    (panel_x + padding, panel_y + line_spacing * 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    small_scale,
                    (200, 200, 200),
                    1
                )
                
                if players:
                    player_y = panel_y + line_spacing * 3
                    for i, (player_id, player) in enumerate(players.items()):
                        if i >= 3:
                            break
                        
                        status = "活跃" if player.is_active else "断开"
                        latency_text = f"{player.latency:.1f}ms" if player.latency > 0 else "N/A"
                        
                        cv2.putText(
                            overlay,
                            f"  {player.player_name}: {status} | {latency_text}",
                            (panel_x + padding, player_y + i * line_spacing),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            small_scale * 0.9,
                            player.color,
                            1
                        )
                else:
                    cv2.putText(
                        overlay,
                        "  等待其他玩家连接...",
                        (panel_x + padding, panel_y + line_spacing * 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        small_scale * 0.9,
                        (150, 150, 150),
                        1
                    )
                
                stats_y = panel_y + panel_h - line_spacing // 2
                queue_size = stats.get('queue_size', 0)
                cv2.putText(
                    overlay,
                    f"发送: {stats['packets_sent']} | 接收: {stats['packets_received']} | 延迟: {stats['average_latency']:.1f}ms | 队列: {queue_size}",
                    (panel_x + padding, stats_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    small_scale * 0.8,
                    (100, 150, 255),
                    1
                )
                
                if is_connected and local_hand_pos:
                    self._render_remote_hands(
                        overlay,
                        collab_manager,
                        small_scale
                    )
                
                alpha = 0.8
                cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
                
            except Exception as e:
                print(f"[协奏可视化] 绘制文本失败: {e}")
                return img
            
            return img
            
        except ImportError as e:
            print(f"[协奏可视化] OpenCV 导入失败: {e}")
            return img
        except Exception as e:
            print(f"[协奏可视化] 渲染失败: {e}")
            return img
    
    def _render_remote_hands(
        self,
        overlay,
        collab_manager: CollaborationManager,
        text_scale: float
    ):
        try:
            import cv2
            
            players = collab_manager.get_all_players()
            
            for player_id, player in players.items():
                latest = collab_manager.get_latest_performance(player_id)
                
                if latest:
                    lx = max(0, min(self._canvas_width - 1, int(latest.left_hand_x)))
                    ly = max(0, min(self._canvas_height - 1, int(latest.left_hand_y)))
                    rx = max(0, min(self._canvas_width - 1, int(latest.right_hand_x)))
                    ry = max(0, min(self._canvas_height - 1, int(latest.right_hand_y)))
                    
                    color = player.color
                    
                    hand_radius_large = int(self._canvas_width * 0.012)
                    hand_radius_small = int(self._canvas_width * 0.009)
                    
                    cv2.circle(overlay, (lx, ly), hand_radius_large, color, -1)
                    cv2.circle(overlay, (lx, ly), hand_radius_large, (255, 255, 255), 2)
                    
                    cv2.circle(overlay, (rx, ry), hand_radius_small, color, -1)
                    cv2.circle(overlay, (rx, ry), hand_radius_small, (255, 255, 255), 2)
                    
                    try:
                        text_x = lx - int(self._canvas_width * 0.023)
                        text_y = ly - int(self._canvas_height * 0.028)
                        
                        cv2.putText(
                            overlay,
                            player.player_name,
                            (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            text_scale * 0.9,
                            color,
                            1
                        )
                    except:
                        pass
                        
        except Exception as e:
            print(f"[协奏可视化] 绘制远程手部失败: {e}")
