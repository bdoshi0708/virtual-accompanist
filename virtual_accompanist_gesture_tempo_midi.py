#!/usr/bin/env python3
import argparse
import threading
import time
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import mido

try:
    import mediapipe as mp
except ImportError:
    print("ERROR: mediapipe is not installed. Run: pip install mediapipe", file=sys.stderr)
    raise

# ----------------------------- Pinch Beat Detection -----------------------------

@dataclass
class BeatDetectorConfig:
    min_interval_s: float = 0.2        # Lower = faster tempo detection (~300 BPM max)
    bpm_smoothing: float = 0.75        # Higher = faster reaction to new tempo
    close_threshold: float = 0.05      # Fingers closer than this = closed
    open_threshold: float = 0.08       # Fingers farther than this = open

class PinchBeatDetector:
    def __init__(self, cfg: BeatDetectorConfig = BeatDetectorConfig()):
        self.cfg = cfg
        self.last_state = "open"
        self.last_beat_time = None
        self.bpm_ema = None
        self.flash_frames = 0

    def update(self, t: float, pinch_dist: float) -> Tuple[bool, Optional[float]]:
        beat = False
        state = self.last_state

        if self.last_state == "open" and pinch_dist < self.cfg.close_threshold:
            now = t
            if (self.last_beat_time is None or
                (now - self.last_beat_time) >= self.cfg.min_interval_s):
                beat = True
                if self.last_beat_time is not None:
                    ibi = now - self.last_beat_time
                    raw_bpm = 60.0 / ibi
                    raw_bpm = max(30.0, min(300.0, raw_bpm))
                    if self.bpm_ema is None:
                        self.bpm_ema = raw_bpm
                    else:
                        a = self.cfg.bpm_smoothing
                        self.bpm_ema = a * raw_bpm + (1 - a) * self.bpm_ema
                self.last_beat_time = now
                self.flash_frames = 3
            state = "closed"

        elif self.last_state == "closed" and pinch_dist > self.cfg.open_threshold:
            state = "open"

        self.last_state = state
        return beat, self.bpm_ema

# ----------------------------- MIDI Clock Thread -----------------------------

class MidiClockThread(threading.Thread):
    def __init__(self, outport: mido.ports.BaseOutput, bpm_getter, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.outport = outport
        self.bpm_getter = bpm_getter
        self._stop = threading.Event()
        self.daemon = True

    def stop(self):
        self._stop.set()

    def run(self):
        try:
            self.outport.send(mido.Message('start'))
        except Exception:
            pass

        while not self._stop.is_set():
            bpm = self.bpm_getter() or 0.0
            if bpm < 1.0:
                time.sleep(0.02)
                continue
            interval = 60.0 / (bpm * 24.0)
            interval = max(0.001, min(0.2, interval))
            try:
                self.outport.send(mido.Message('clock'))
            except Exception:
                pass
            time.sleep(interval)

# ----------------------------- Helpers -----------------------------

def get_landmark_xy(hand_landmarks, landmark_index):
    lm = hand_landmarks.landmark[landmark_index]
    return lm.x, lm.y

def draw_overlay(frame, bpm: Optional[float], beat: bool, hand_xy: Optional[Tuple[float, float]], flash_frames: int):
    h, w = frame.shape[:2]
    if hand_xy is not None:
        x, y = hand_xy
        cv2.circle(frame, (int(x * w), int(y * h)), 10, (0, 255, 0), -1)
    text = f"BPM: {bpm:.1f}" if bpm else "BPM: --"
    color = (0, 255, 255) if beat else (255, 255, 255)
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
    if flash_frames > 0:
        cv2.circle(frame, (w//2, h//2), 60, (0, 0, 255), -1)
    cv2.putText(frame, "Press 'q' to quit", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)

def open_midi_output(preferred_name: Optional[str] = None):
    outport = None
    try:
        names = mido.get_output_names()
        if not names:
            print("No MIDI OUT ports found.", file=sys.stderr)
            return None
        if preferred_name and preferred_name in names:
            outport = mido.open_output(preferred_name)
        else:
            candidate = next((n for n in names if "Through" not in n), names[0])
            outport = mido.open_output(candidate)
        print(f"Opened MIDI OUT: {outport.name}")
    except Exception as e:
        print(f"Failed to open MIDI OUT: {e}", file=sys.stderr)
    return outport

# ----------------------------- Main -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Virtual Accompanist (pinch-trigger MIDI, low latency)")
    parser.add_argument("--out-port", type=str, default=None, help="MIDI output port name")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    args = parser.parse_args()

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1,
                           min_detection_confidence=0.5,
                           min_tracking_confidence=0.5)
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.", file=sys.stderr)
        return

    outport = open_midi_output(args.out_port)
    bpm_shared = {"value": 0.0}
    bpm_lock = threading.Lock()

    def get_bpm():
        with bpm_lock:
            return bpm_shared["value"]

    clock_thread = None
    if outport is not None:
        clock_thread = MidiClockThread(outport, get_bpm)
        clock_thread.start()

    detector = PinchBeatDetector()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        beat = False
        bpm_val = None
        hand_xy = None

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            ix, iy = get_landmark_xy(hand, mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP)
            tx, ty = get_landmark_xy(hand, mp.solutions.hands.HandLandmark.THUMB_TIP)
            pinch_dist = np.linalg.norm([ix - tx, iy - ty])
            hand_xy = (ix, iy)
            t = time.perf_counter()
            beat, bpm_val = detector.update(t, pinch_dist)

            with bpm_lock:
                if bpm_val:
                    bpm_shared["value"] = bpm_val

            if beat and outport is not None:
                try:
                    outport.send(mido.Message('note_on', note=76, velocity=90, channel=9))
                    outport.send(mido.Message('note_off', note=76, velocity=0, channel=9))
                except Exception:
                    pass

        draw_overlay(frame, bpm_val, beat, hand_xy, detector.flash_frames)
        if detector.flash_frames > 0:
            detector.flash_frames -= 1
        cv2.imshow("Virtual Accompanist - Pinch Trigger (Low Latency)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if clock_thread:
        clock_thread.stop()
    if outport:
        try:
            outport.send(mido.Message('stop'))
        except Exception:
            pass
        outport.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
