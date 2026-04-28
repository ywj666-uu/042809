import cv2
import numpy as np
from typing import Dict, Tuple, List, Optional, Any
from dataclasses import dataclass
import random


@dataclass
class MusicNote:
    value: float
    string: int
    fret: int
    duration: float
    note_name: str
    x: float = 0.0
    y: float = 0.0


@dataclass
class Chord:
    name: str
    notes: List[MusicNote]
    x: float = 0.0


class ARSheetMusicRenderer:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        
        self.sheet_music_x = int(width * 0.05)
        self.sheet_music_y = int(height * 0.05)
        self.sheet_music_width = int(width * 0.25)
        self.sheet_music_height = int(height * 0.35)
        
        self.note_speed = 2.0
        self.notes: List[MusicNote] = []
        self.chords: List[Chord] = []
        
        self.note_spacing = 60
        self.line_height = 30
        
        self.current_playing_note: Optional[MusicNote] = None
        self.current_playing_chord: Optional[Chord] = None
        
        self.note_colors = {
            1: (255, 100, 100),
            2: (255, 180, 100),
            3: (255, 255, 100),
            4: (100, 255, 100),
            5: (100, 180, 255),
            6: (180, 100, 255),
        }
        
        self.string_names = ['E', 'A', 'D', 'G', 'B', 'e']
        self.note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        self._initialize_demo_notation()
        
        self.is_enabled = True
        self.show_chords = True
        self.show_notation = True
        
    def _initialize_demo_notation(self):
        demo_notes = [
            (329.63, 5, 0, 1.0, 'E4'),
            (293.66, 4, 0, 1.0, 'B3'),
            (261.63, 3, 2, 1.0, 'C4'),
            (293.66, 4, 0, 1.0, 'B3'),
            (329.63, 5, 0, 1.0, 'E4'),
            (349.23, 5, 3, 1.0, 'F4'),
            (369.99, 5, 5, 1.0, 'F#4'),
            (392.00, 5, 7, 1.0, 'G4'),
        ]
        
        for i, (freq, string, fret, duration, name) in enumerate(demo_notes):
            note = MusicNote(
                value=freq,
                string=string,
                fret=fret,
                duration=duration,
                note_name=name,
                x=self.sheet_music_width + i * self.note_spacing + 100,
                y=self.sheet_music_y + self.sheet_music_height // 2
            )
            self.notes.append(note)
        
        demo_chords = [
            ('C', [(196.00, 3, 0, 'G3'), (261.63, 2, 2, 'C4'), (329.63, 0, 3, 'E4')]),
            ('G', [(196.00, 3, 0, 'G3'), (246.94, 1, 0, 'B3'), (293.66, 0, 0, 'D4')]),
            ('Am', [(220.00, 2, 0, 'A3'), (261.63, 1, 1, 'C4'), (329.63, 0, 2, 'E4')]),
            ('F', [(174.61, 2, 3, 'F3'), (220.00, 1, 0, 'A3'), (261.63, 0, 1, 'C4')]),
        ]
        
        for i, (chord_name, chord_notes) in enumerate(demo_chords):
            notes_list = []
            for freq, string, fret, name in chord_notes:
                notes_list.append(MusicNote(
                    value=freq,
                    string=string,
                    fret=fret,
                    duration=1.0,
                    note_name=name
                ))
            chord = Chord(
                name=chord_name,
                notes=notes_list,
                x=self.sheet_music_width + i * 150 + 100
            )
            self.chords.append(chord)
    
    def update_notes_position(self):
        for note in self.notes:
            note.x -= self.note_speed
        
        for chord in self.chords:
            chord.x -= self.note_speed
        
        self.notes = [n for n in self.notes if n.x > self.sheet_music_x - 50]
        self.chords = [c for c in self.chords if c.x > self.sheet_music_x - 50]
        
        if len(self.notes) < 5:
            self._regenerate_notes()
        if len(self.chords) < 2:
            self._regenerate_chords()
    
    def _regenerate_notes(self):
        last_x = max([n.x for n in self.notes]) if self.notes else self.sheet_music_width
        
        freqs = [329.63, 293.66, 261.63, 349.23, 392.00]
        strings = [5, 4, 3, 5, 5]
        frets = [0, 0, 2, 3, 7]
        names = ['E4', 'B3', 'C4', 'F4', 'G4']
        
        for i in range(3):
            idx = random.randint(0, len(freqs) - 1)
            note = MusicNote(
                value=freqs[idx],
                string=strings[idx],
                fret=frets[idx],
                duration=1.0,
                note_name=names[idx],
                x=last_x + (i + 1) * self.note_spacing,
                y=self.sheet_music_y + self.sheet_music_height // 2
            )
            self.notes.append(note)
    
    def _regenerate_chords(self):
        last_x = max([c.x for c in self.chords]) if self.chords else self.sheet_music_width
        
        chord_prog = [
            ('C', [(196.00, 3, 0, 'G3'), (261.63, 2, 2, 'C4'), (329.63, 0, 3, 'E4')]),
            ('G', [(196.00, 3, 0, 'G3'), (246.94, 1, 0, 'B3'), (293.66, 0, 0, 'D4')]),
            ('Am', [(220.00, 2, 0, 'A3'), (261.63, 1, 1, 'C4'), (329.63, 0, 2, 'E4')]),
        ]
        
        for i in range(2):
            idx = random.randint(0, len(chord_prog) - 1)
            chord_name, chord_notes_data = chord_prog[idx]
            notes_list = []
            for freq, string, fret, name in chord_notes_data:
                notes_list.append(MusicNote(
                    value=freq,
                    string=string,
                    fret=fret,
                    duration=1.0,
                    note_name=name
                ))
            chord = Chord(
                name=chord_name,
                notes=notes_list,
                x=last_x + (i + 1) * 150
            )
            self.chords.append(chord)
    
    def set_current_playing(
        self,
        note_info: Optional[Dict[str, Any]] = None,
        string_idx: int = 0,
        fret: int = 0
    ):
        if note_info is None:
            self.current_playing_note = None
            return
        
        note_name = note_info.get('note_name', 'N/A')
        frequency = note_info.get('frequency', 0)
        
        self.current_playing_note = MusicNote(
            value=frequency,
            string=string_idx,
            fret=fret,
            duration=1.0,
            note_name=note_name
        )
    
    def render(self, img: np.ndarray) -> np.ndarray:
        if not self.is_enabled:
            return img
        
        if self.show_notation:
            img = self._render_sheet_music_lines(img)
            img = self._render_moving_notes(img)
        
        if self.show_chords:
            img = self._render_chord_guide(img)
        
        if self.current_playing_note:
            img = self._render_current_note(img)
        
        return img
    
    def _render_sheet_music_lines(self, img: np.ndarray) -> np.ndarray:
        overlay = img.copy()
        
        x1 = self.sheet_music_x
        x2 = self.sheet_music_x + self.sheet_music_width
        y_base = self.sheet_music_y
        
        cv2.rectangle(
            overlay,
            (x1 - 5, y_base - 5),
            (x2 + 5, y_base + self.sheet_music_height + 5),
            (30, 30, 30),
            -1
        )
        
        cv2.rectangle(
            overlay,
            (x1 - 5, y_base - 5),
            (x2 + 5, y_base + self.sheet_music_height + 5),
            (255, 200, 100),
            2
        )
        
        line_count = 6
        for i in range(line_count):
            y = y_base + self.line_height * (i + 1)
            cv2.line(
                overlay,
                (x1, y),
                (x2, y),
                (200, 200, 200),
                1
            )
            
            cv2.putText(
                overlay,
                self.string_names[line_count - 1 - i],
                (x1 - 20, y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (150, 150, 150),
                1
            )
        
        trigger_x = x1 + 30
        cv2.line(
            overlay,
            (trigger_x, y_base),
            (trigger_x, y_base + self.sheet_music_height),
            (0, 255, 255),
            2
        )
        
        cv2.putText(
            overlay,
            "🎵 简谱指引",
            (x1 + 10, y_base - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 200, 100),
            2
        )
        
        alpha = 0.7
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def _render_moving_notes(self, img: np.ndarray) -> np.ndarray:
        x1 = self.sheet_music_x
        x2 = self.sheet_music_x + self.sheet_music_width
        y_base = self.sheet_music_y
        
        for note in self.notes:
            if x1 <= note.x <= x2:
                string_idx = note.string
                y = y_base + self.line_height * (6 - string_idx)
                
                color = self.note_colors.get(string_idx + 1, (255, 255, 255))
                
                cv2.circle(
                    img,
                    (int(note.x), y),
                    12,
                    color,
                    -1
                )
                
                cv2.circle(
                    img,
                    (int(note.x), y),
                    12,
                    (255, 255, 255),
                    2
                )
                
                cv2.putText(
                    img,
                    str(note.fret),
                    (int(note.x) - 6, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    1
                )
        
        return img
    
    def _render_chord_guide(self, img: np.ndarray) -> np.ndarray:
        panel_x = self.width - 220
        panel_y = self.sheet_music_y
        panel_width = 210
        panel_height = 150
        
        overlay = img.copy()
        
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (30, 30, 30),
            -1
        )
        
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (100, 200, 255),
            2
        )
        
        cv2.putText(
            overlay,
            "🎸 和弦指法",
            (panel_x + 10, panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (100, 200, 255),
            2
        )
        
        display_chords = self.chords[:2]
        for i, chord in enumerate(display_chords):
            chord_x = panel_x + 10 + i * 100
            chord_y = panel_y + 45
            
            cv2.putText(
                overlay,
                f"{chord.name}",
                (chord_x, chord_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            fret_y = chord_y + 20
            for j, note in enumerate(chord.notes[:3]):
                cv2.putText(
                    overlay,
                    f"{note.note_name}({note.fret})",
                    (chord_x, fret_y + j * 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (180, 180, 180),
                    1
                )
        
        alpha = 0.7
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def _render_current_note(self, img: np.ndarray) -> np.ndarray:
        note = self.current_playing_note
        if note is None:
            return img
        
        panel_x = self.width - 220
        panel_y = self.height - 120
        panel_width = 210
        panel_height = 100
        
        overlay = img.copy()
        
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (50, 50, 80),
            -1
        )
        
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            (0, 255, 100),
            2
        )
        
        cv2.putText(
            overlay,
            "当前演奏",
            (panel_x + 10, panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 100),
            1
        )
        
        note_text = f"{note.note_name}  琴弦:{note.string + 1}  品:{note.fret}"
        cv2.putText(
            overlay,
            note_text,
            (panel_x + 10, panel_y + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )
        
        freq_text = f"频率: {note.value:.1f}Hz"
        cv2.putText(
            overlay,
            freq_text,
            (panel_x + 10, panel_y + 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 255, 150),
            1
        )
        
        alpha = 0.8
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def toggle_notation(self):
        self.show_notation = not self.show_notation
    
    def toggle_chords(self):
        self.show_chords = not self.show_chords
    
    def toggle_enabled(self):
        self.is_enabled = not self.is_enabled
        return self.is_enabled


class FretboardVisualizer:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        
        self.fretboard_x = int(width * 0.02)
        self.fretboard_y = int(height * 0.55)
        self.fretboard_width = int(width * 0.4)
        self.fretboard_height = int(height * 0.35)
        
        self.string_count = 6
        self.fret_count = 12
        
        self.note_markers: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        
        self.open_notes = [82.41, 110.00, 146.83, 196.00, 246.94, 329.63]
        self.string_colors = [
            (255, 100, 100),
            (255, 180, 100),
            (255, 255, 100),
            (100, 255, 100),
            (100, 180, 255),
            (180, 100, 255),
        ]
        
        self.is_enabled = True
        self.active_positions: Dict[int, int] = {}
        
    def set_active_note(self, string_idx: int, fret: int):
        if 0 <= string_idx < self.string_count:
            self.active_positions[string_idx] = fret
    
    def clear_active_notes(self):
        self.active_positions.clear()
    
    def render(self, img: np.ndarray) -> np.ndarray:
        if not self.is_enabled:
            return img
        
        overlay = img.copy()
        
        x1 = self.fretboard_x
        y1 = self.fretboard_y
        x2 = x1 + self.fretboard_width
        y2 = y1 + self.fretboard_height
        
        neck_color = (101, 67, 33)
        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            neck_color,
            -1
        )
        
        fret_spacing = self.fretboard_width / (self.fret_count + 1)
        for i in range(self.fret_count + 1):
            fx = x1 + int(fret_spacing * (i + 1))
            cv2.line(
                overlay,
                (fx, y1),
                (fx, y2),
                (200, 200, 200),
                2
            )
            
            if i in [2, 4, 6, 8, 11]:
                dot_y = y1 + self.fretboard_height // 2
                dot_x = fx - int(fret_spacing // 2)
                if i == 11:
                    cv2.circle(overlay, (dot_x, dot_y - 15), 6, (255, 255, 255), -1)
                    cv2.circle(overlay, (dot_x, dot_y + 15), 6, (255, 255, 255), -1)
                else:
                    cv2.circle(overlay, (dot_x, dot_y), 6, (255, 255, 255), -1)
        
        string_spacing = self.fretboard_height / (self.string_count + 1)
        for i in range(self.string_count):
            sy = y1 + int(string_spacing * (i + 1))
            thickness = 3 - i // 3
            
            cv2.line(
                overlay,
                (x1, sy),
                (x2, sy),
                self.string_colors[i],
                max(1, thickness)
            )
            
            cv2.putText(
                overlay,
                str(i + 1),
                (x1 - 20, sy + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.string_colors[i],
                1
            )
        
        for string_idx, fret in self.active_positions.items():
            if 0 <= string_idx < self.string_count:
                sy = y1 + int(string_spacing * (string_idx + 1))
                fx = x1 + int(fret_spacing * (fret + 0.5))
                
                color = self.string_colors[string_idx]
                cv2.circle(
                    overlay,
                    (fx, sy),
                    15,
                    color,
                    -1
                )
                cv2.circle(
                    overlay,
                    (fx, sy),
                    15,
                    (255, 255, 255),
                    2
                )
                
                if fret == 0:
                    cv2.putText(
                        overlay,
                        "O",
                        (fx - 6, sy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 0),
                        2
                    )
                else:
                    cv2.putText(
                        overlay,
                        str(fret),
                        (fx - 6, sy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 0),
                        2
                    )
        
        cv2.putText(
            overlay,
            "🎸 指板可视化",
            (x1, y1 - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (100, 200, 255),
            2
        )
        
        alpha = 0.85
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        
        return img
    
    def toggle_enabled(self):
        self.is_enabled = not self.is_enabled
        return self.is_enabled
