"""
Hand Tracking via MediaPipe Tasks → OSC → TouchDesigner

Dieses Skript erfasst Videodaten von einer Azure Kinect-Kamera, erkennt Hände mit MediaPipe,
filtert/glättet die Koordinaten, überprüft die Position relativ zu einem Region of Interest (ROI)
und sendet die Daten über OSC an TouchDesigner.
"""
import os
import cv2
import math
import numpy as np
import time
from pythonosc import udp_client
from pyk4a import PyK4A, Config, ColorResolution, ImageFormat, DepthMode
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core import image as mp_image

# ─── Konstanten Konfiguration ────────────────────────────────────────────────────────────
OSC_IP        = "127.0.0.1"
OSC_PORT      = 7000          

#Bewegungsschwellwert (normalisierte Einheiten/Frame)
SPEED_THRESHOLD  = 0.15  

# Erforderliche Zeit in Sekunden, die beide Hände stillstehen müssen
STILLNESS_TIME_THRESHOLD = 2.0   

# Toleranzzeit in Sekunden, bevor die Hände als außerhalb des ROI gelten
OUT_OF_ROI_TIME_THRESHOLD = 1.0  

# Dämpfungsfaktor für die Handpositionsglättung (EMA-Filter)
SMOOTHING_FACTOR = 0.25

# Dämpfungsfaktor für die weiche ROI-Verschiebung (Exponential Decay)
ROI_SMOOTHING = 0.15

# Pfad zum MediaPipe Hand Landmarker Modell
MODEL_PATH    = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

# Initialer Region of Interest (ROI) Eckpunkte (normalisiert 0..1)
INITIAL_ROI_POINTS = [
    (0.25, 0.1),  # Punkt 1, Oben-Links
    (0.7, 0.1),   # Punkt 2, Oben-Rechts
    (0.7, 0.65),  # Punkt 3, Unten-Rechts
    (0.25, 0.65), # Punkt 4, Unten-Links
]

# Wenn True: nur Daten senden, wenn sich die Hände innerhalb des ROI befinden
ROI_ENABLED = True

# Gewünschte relative Y-Position der Hände im ROI bei automatischer Zentrierung
# (0.0 = am oberen Rand des ROI, 1.0 = am unteren Rand des ROI)
ROI_HAND_REL_Y = 0.7

# Verbindungen der Hand-Landmarks für die visuelle Darstellung
LANDMARK_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

# ─── Globale Variablen ──────────────────────────────────────────────

# Kinect-Kamer initialisieren
k4a = PyK4A(Config(
    color_resolution=ColorResolution.RES_720P,
    color_format=ImageFormat.COLOR_BGRA32,
    depth_mode=DepthMode.OFF,
    synchronized_images_only=False,
))
k4a.start()

# Aktuelle Eckpunkte des ROI (kann zur Laufzeit verschoben werden)
roi_points = list(INITIAL_ROI_POINTS)

# Ziel-Zentrum für die weiche ROI-Interpolation
target_roi_center = None

# ─── Hilfsfunktionen ──────────────────────────────────────────────────────────

def create_detector():
    """Erstellt und konfiguriert den MediaPipe Hand-Landmarker Detektor."""
    base_options = BaseOptions(model_asset_path=MODEL_PATH)
    options = hand_landmarker.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=VisionTaskRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.6,
    )
    return hand_landmarker.HandLandmarker.create_from_options(options)


def calc_hand_position(landmarks):
    """Berechnet das normalisierte geometrische Zentrum einer Hand aus ihren Landmarks."""
    x = sum(p.x for p in landmarks) / len(landmarks)
    y = sum(p.y for p in landmarks) / len(landmarks)
    return (x, y)


def is_point_in_polygon(x, y, polygon):
    """Prüft mittels Raycasting-Algorithmus, ob ein Punkt (x,y) in einem Polygon liegt.
    Erwartet normalisierte Koordinaten (0..1) für den Punkt und das Polygon.
    """
    inside = False
    n = len(polygon)
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[(i + 1) % n]
        intersect = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
        )
        if intersect:
            inside = not inside
    return inside


def draw_roi(frame, polygon, color=(0, 255, 255), thickness=2):
    """Zeichnet das Region of Interest (ROI) Polygon auf das Videobild."""
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for (x, y) in polygon]
    cv2.polylines(frame, [np.array(pts, dtype=np.int32)], isClosed=True, color=color, thickness=thickness)


def draw_landmarks(frame, landmarks):
    """Zeichnet die Hand-Landmarks und deren Verbindungen auf das Videobild."""
    h, w = frame.shape[:2]
    for start, end in LANDMARK_CONNECTIONS:
        if start < len(landmarks) and end < len(landmarks):
            p1 = landmarks[start]
            p2 = landmarks[end]
            cv2.line(
                frame,
                (int(p1.x * w), int(p1.y * h)),
                (int(p2.x * w), int(p2.y * h)),
                (0, 255, 0),
                2,
            )

    for idx, point in enumerate(landmarks):
        x = int(point.x * w)
        y = int(point.y * h)
        color = (0, 0, 255) if idx == 0 else (255, 0, 0) if idx in [4, 8, 12, 16, 20] else (0, 255, 0)
        cv2.circle(frame, (x, y), 4, color, -1)
        

def map_point_to_roi(x, y, current_roi):
    """Projiziert einen normalisierten Punkt (x,y) des Bildes in ROI-relative Koordinaten (0..1).
    Gibt (rx, ry) begrenzt auf [0, 1] zurück. (0,0) ist Oben-Links, (1,1) ist Unten-Rechts im ROI.
    """
    xs = [p[0] for p in current_roi]
    ys = [p[1] for p in current_roi]
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    w = max_x - min_x if max_x - min_x != 0 else 1e-6
    h = max_y - min_y if max_y - min_y != 0 else 1e-6
    rx = (x - min_x) / w
    ry = (y - min_y) / h

    rx = max(0.0, min(1.0, rx))
    ry = max(0.0, min(1.0, ry))
    return (rx, ry)
        
def set_target_roi_center(cx, cy):
    """Setzt das neue Zielzentrum für die weiche ROI-Interpolation."""
    global target_roi_center
    target_roi_center = (cx, cy)

def update_roi_center(dt):
    """Interpoliert das ROI in Richtung des festgelegten target_roi_center.
    Erreicht einen flüssigen Übergang unabhängig von der Bildrate.
    """
    global roi_points, target_roi_center
    if target_roi_center is None:
        return
    
    # Aktuelle Halbwertsbreite und -höhe berechnen
    x0, y0 = roi_points[0]
    x1, y1 = roi_points[2]
    half_w = (x1 - x0) / 2.0
    half_h = (y1 - y0) / 2.0

    # Aktuelle Zentrums-Koordinaten ermitteln
    current_cx = x0 + half_w
    current_cy = y0 + half_h

    # Frameraten-unabhängigen Interpolationsfaktor berechnen
    lerp_factor = 1.0 - math.exp(-dt / (1.0 / (60.0 * ROI_SMOOTHING)))
    lerp_factor = max(0.0, min(1.0, lerp_factor))
    target_cx, target_cy_raw = target_roi_center
    
    # Begrenzung des Zielzentrums, damit das ROI das Bild nicht verlässt
    target_cx = max(half_w, min(1.0 - half_w, target_cx))
    
    # Vertikale Verschiebung berechnen, so dass Hände bei ROI_HAND_REL_Y platziert werden
    target_cy = target_cy_raw + half_h * (1 - 2 * ROI_HAND_REL_Y)
    target_cy = max(half_h, min(1.0 - half_h, target_cy))

    # Neue Zentren interpolieren
    new_cx = current_cx + (target_cx - current_cx) * lerp_factor
    new_cy = current_cy + (target_cy - current_cy) * lerp_factor

    # ROI-Punkte neu ausrichten
    roi_points = [
        (new_cx - half_w, new_cy - half_h),
        (new_cx + half_w, new_cy - half_h),
        (new_cx + half_w, new_cy + half_h),
        (new_cx - half_w, new_cy + half_h),
    ]
    # Interpolation beenden, wenn das Ziel nahe genug erreicht ist
    if abs(new_cx - target_cx) < 0.001 and abs(new_cy - target_cy) < 0.001:
        target_roi_center = None

# ─── Hauptprogramm ────────────────────────────────────────────────────────────


def main():
    client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT)
    detector = create_detector()

    # Globale Zustände zur Berechnung von Bewegung und Stille (löst den ROI-Ausschluss)
    global_smooth_positions = [None, None]
    global_prev_positions = [None, None]
    stillness_timer = [0.0, 0.0]
    out_of_roi_timer = 0.0
    prev_time = time.perf_counter()


    # Zustandsvariablen für flower_flag (Bildschirmschoner-Logik)
    flower_flag = 0
    prev_both_still = 0
    prev_flower_flag = 0

    print(f"Sende OSC → {OSC_IP}:{OSC_PORT}")
    print("Beenden mit der Taste 'q' im Videofenster.")
    
    while True:
        capture = k4a.get_capture()
        if capture is None or capture.color is None:
            continue
        frame = capture.color
        now = time.perf_counter()
        dt = now - prev_time
        prev_time = now

        # Weiche ROI-Verschiebung aktualisieren
        update_roi_center(dt)

        # Performance-Optimierung: Bild verkleinern für schnellere Hand-Erkennung
        small_w, small_h = 640, 360
        small_rgb = cv2.resize(frame, (small_w, small_h))
        small_rgb = cv2.cvtColor(small_rgb, cv2.COLOR_BGRA2RGB)
        mp_frame = mp_image.Image(
            image_format=mp_image.ImageFormat.SRGB,
            data=small_rgb,
        )

        timestamp_ms = int(time.time() * 1000)
        try:
            result = detector.detect_for_video(mp_frame, timestamp_ms)
        except Exception as e:
            print(f"MediaPipe Fehler: {e}")
            continue

        detected_hands = set()
        global_speed_flag = 0
        both_still_flag = 0
        hands_in_roi_flag = 0
        hand_detected_in_roi_this_frame = False

        # Temporärer Speicher für die Sendedaten dieses Frames
        current_frame_data = {
            0: {"pos": [0.0, 0.0], "speed": 0.0, "pos_roi": [0.0, 0.0]},
            1: {"pos": [0.0, 0.0], "speed": 0.0, "pos_roi": [0.0, 0.0], "thumb_mid_dist": 0.0}
        }

        if result and result.hand_landmarks:
            for detection_idx, lm in enumerate(result.hand_landmarks):
                if detection_idx >= len(result.handedness):
                    continue

                # Hand-ID basierend auf Handedness bestimmen (0=Links, 1=Rechts)
                handedness = result.handedness[detection_idx][0]
                hand_id = 0 if handedness.category_name == "Left" else 1
                detected_hands.add(hand_id)
                draw_landmarks(frame, lm)
                raw_position = calc_hand_position(lm)

                # 1. Globale Positionsglättung & Geschwindigkeitsberechnung
                if global_smooth_positions[hand_id] is None:
                    global_smooth_positions[hand_id] = raw_position
                else:
                    global_smooth_positions[hand_id] = (
                        SMOOTHING_FACTOR * raw_position[0] + (1 - SMOOTHING_FACTOR) * global_smooth_positions[hand_id][0],
                        SMOOTHING_FACTOR * raw_position[1] + (1 - SMOOTHING_FACTOR) * global_smooth_positions[hand_id][1]
                    )

                pos = global_smooth_positions[hand_id]

                if global_prev_positions[hand_id] is not None and dt > 0:
                    dx = pos[0] - global_prev_positions[hand_id][0]
                    dy = pos[1] - global_prev_positions[hand_id][1]
                    speed = math.sqrt(dx * dx + dy * dy) / dt
                else:
                    speed = 0.0
                global_prev_positions[hand_id] = pos

                # Stille-Timer basierend auf globaler Bewegung aktualisieren
                if speed > SPEED_THRESHOLD:
                    global_speed_flag = 1
                    stillness_timer[hand_id] = 0.0
                else:
                    stillness_timer[hand_id] += dt

                # 2. ROI-Zugehörigkeit prüfen
                in_roi = True
                if ROI_ENABLED:
                    in_roi = is_point_in_polygon(pos[0], pos[1], roi_points)
                if in_roi:
                    hand_detected_in_roi_this_frame = True
                    roi_rel = map_point_to_roi(pos[0], pos[1], roi_points)
                    current_frame_data[hand_id]["pos"] = list(pos)
                    current_frame_data[hand_id]["pos_roi"] = [roi_rel[0], roi_rel[1]]
                    current_frame_data[hand_id]["speed"] = speed
                    if hand_id == 1:
                        thumb = lm[4]
                        middle = lm[12]

                        # Z-Achsen-Kompensation für Abstandsmessung zwischen Daumen und Mittelfinger
                        thumb_mid_distance = math.sqrt(
                            (thumb.x - middle.x) ** 2 + (thumb.y - middle.y) ** 2 + (thumb.z - middle.z) ** 2
                        )
                        current_frame_data[1]["thumb_mid_dist"] = thumb_mid_distance

                    # ROI-relative Koordinaten im Videofenster ausgeben
                    hand_name = "Links" if hand_id == 0 else "Rechts"
                    cv2.putText(
                        frame,
                        f"Hand {hand_name}: ROI_X {roi_rel[0]:.3f} ROI_Y {roi_rel[1]:.3f}",
                        (10, 30 + hand_id * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

            # Zustände für nicht erkannte Hände zurücksetzen
            for hand_id in range(2):
                if hand_id not in detected_hands:
                    global_smooth_positions[hand_id] = None
                    global_prev_positions[hand_id] = None
                    stillness_timer[hand_id] = 0.0

            # Aktivitätsstatus im ROI ermitteln
            if hand_detected_in_roi_this_frame:
                hands_in_roi_flag = 1
                out_of_roi_timer = 0.0
            else:
                out_of_roi_timer += dt
                hands_in_roi_flag = 0 if out_of_roi_timer >= OUT_OF_ROI_TIME_THRESHOLD else 1

            # Überprüfung, ob beide Hände global stillstehen (für Auto-Center-Auslösung)
            if len(detected_hands) == 2 and stillness_timer[0] >= STILLNESS_TIME_THRESHOLD and stillness_timer[1] >= STILLNESS_TIME_THRESHOLD:
                both_still_flag = 1
        else:
            # Keine Hände im gesamten Frame erkannt
            for missing_idx in range(2):
                global_smooth_positions[missing_idx] = None
                global_prev_positions[missing_idx] = None
                stillness_timer[missing_idx] = 0.0
            out_of_roi_timer += dt
            hands_in_roi_flag = 0 if out_of_roi_timer >= OUT_OF_ROI_TIME_THRESHOLD else 1
            cv2.putText(frame, "Keine Haende erkannt", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)


        # ─── Auto-Center Logik (Zentrierung auf Hände bei Stille) ─────────────
        # Nur zentrieren, wenn beide Hände still werden und der interaktive Zustand neu startet
        if both_still_flag == 1 and prev_both_still == 0 and prev_flower_flag == 0:
            p0 = global_smooth_positions[0]
            p1 = global_smooth_positions[1]
            if p0 is not None and p1 is not None:
                avg_x = (p0[0] + p1[0]) / 2.0
                avg_y = (p0[1] + p1[1]) / 2.0
                set_target_roi_center(avg_x, avg_y)

        # flower_flag-Status bestimmen
        if both_still_flag == 1 and hands_in_roi_flag == 1:
            flower_flag = 1
        elif hands_in_roi_flag == 0:
            flower_flag = 0

        # ─── OSC-Übertragung ──────────────────────────────────────────────────
        try:
            active_hands_count = len(detected_hands)
            if flower_flag == 1:
                # Interaktiver Zustand: Sende ROI-relative Werte
                client.send_message("/hand/0/position", current_frame_data[0]["pos_roi"])
                client.send_message("/hand/0/speed", [current_frame_data[0]["speed"]])
                client.send_message("/hand/1/position", current_frame_data[1]["pos_roi"])
                client.send_message("/hand/1/speed", [current_frame_data[1]["speed"]])
                client.send_message("/hand/1/thumb_mid_distance", [current_frame_data[1]["thumb_mid_dist"]])
                client.send_message("/hand/speed_flag", [global_speed_flag])
            else:
                # Idle/Screensaver Zustand: Sende neutrale Standardwerte
                client.send_message("/hand/0/position", [0.0, 0.0])
                client.send_message("/hand/0/speed", [0.0])
                client.send_message("/hand/1/position", [0.0, 0.0])
                client.send_message("/hand/1/speed", [0.0])
                client.send_message("/hand/1/thumb_mid_distance", [0.0])
                client.send_message("/hand/speed_flag", [0])

            # System-Flags werden zur Synchronisierung immer gesendet
            client.send_message("/hand/active", [active_hands_count])
            client.send_message("/hand/both_still", [both_still_flag])
            client.send_message("/hand/active_flag", [hands_in_roi_flag])
            client.send_message("/hand/flower_flag", [flower_flag])
        except Exception as osc_err:
            print(f"OSC Sende-Fehler: {osc_err}")

        
        # Status für die Auswertung im nächsten Frame sichern
        prev_both_still = both_still_flag
        prev_flower_flag = flower_flag

        # ─── Visualisierung und UI ────────────────────────────────────────────
        cv2.putText(
            frame,
            f"Flower State: {flower_flag}  speedFlag: {global_speed_flag}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 255) if flower_flag else (100, 100, 100),
            2,
        )

        fps = 1.0 / dt if dt > 0 else 0.0
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        try:
            draw_roi(frame, roi_points)
        except Exception:
            pass

        cv2.imshow("Hand Tracking (q = beenden)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    k4a.stop()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()