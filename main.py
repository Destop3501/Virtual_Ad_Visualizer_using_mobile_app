"""
Virtual Ad Visualizer - Spatial Wall Anchor & Relocalization (Raptor Broadcast Style)

Workflow:
1. Point your mobile camera at the desired spot on a wall and click 4 corners ONCE.
   - Saves a Reference Wall snapshot + 4 corners (`anchor_data/`).
2. Move your mobile camera anywhere around the room:
   - Pointing AWAY from that wall spot -> Poster AUTOMATICALLY HIDES.
   - Every time you come BACK to that wall position -> Camera recognizes the wall landmarks,
     recovers the live 3D perspective angle, and AUTOMATICALLY SHOWS the poster on that exact spot!
"""

import sys
import time
import cv2
import numpy as np
from src.wall_anchor_tracker import WallAnchorTracker
from src.cricket_ad_engine import CricketAdEngine

WINDOW_NAME = "Virtual Ad Visualizer - Spatial Wall Anchor"


def draw_reference_pip(frame, tracker):
    """
    When scanning for the saved wall, draws a small picture-in-picture preview of the saved
    target wall in the bottom-right corner so the operator remembers the exact anchored spot.
    """
    if tracker.ref_bgr is None or tracker.ref_corners is None:
        return

    fh, fw = frame.shape[:2]
    pip_w, pip_h = 140, 100
    if fw < 360 or fh < 260:
        return

    rh, rw = tracker.ref_bgr.shape[:2]
    pip = cv2.resize(tracker.ref_bgr, (pip_w, pip_h), interpolation=cv2.INTER_AREA)
    scaled_pts = tracker.ref_corners.copy()
    scaled_pts[:, 0] *= pip_w / float(rw)
    scaled_pts[:, 1] *= pip_h / float(rh)
    cv2.polylines(pip, [np.round(scaled_pts).astype(np.int32)], True, (0, 255, 0), 2)

    x1 = fw - pip_w - 14
    y1 = fh - pip_h - 36
    frame[y1:y1 + pip_h, x1:x1 + pip_w] = pip
    cv2.rectangle(frame, (x1, y1), (x1 + pip_w, y1 + pip_h), (0, 165, 255), 2)
    cv2.putText(frame, "SAVED WALL SPOT", (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)


def draw_hud(frame, tracker, fps, engine):
    h, w = frame.shape[:2]

    # Top translucent broadcast bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (12, 12, 12), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    if not tracker.has_anchor:
        dot_color = (0, 215, 255)
        status_text = f"STEP 1: SELECT WALL POSITION ({len(tracker.pin_points)}/4)"
    elif tracker.is_tracking:
        dot_color = (0, 255, 0)
        status_text = "WALL POSITION RECOGNIZED: AD LIVE"
    else:
        dot_color = (0, 165, 255)
        status_text = "POINT CAMERA AT SAVED WALL..."

    cv2.circle(frame, (22, 25), 8, dot_color, -1)
    cv2.putText(frame, status_text, (38, 30), cv2.FONT_HERSHEY_DUPLEX, 0.54, dot_color, 1, cv2.LINE_AA)

    if tracker.has_anchor:
        ad_name, _ = engine.get_current_ad()
        occ_str = "ON" if engine.occlusion_enabled else "OFF"
        cv2.putText(frame, f"AD: {ad_name}", (385, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(frame, f"OCCLUSION:{occ_str}", (w - 235, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, f"FPS:{fps:.0f}", (w - 82, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 255, 0), 1, cv2.LINE_AA)

    if tracker.has_anchor:
        if not tracker.is_tracking:
            draw_reference_pip(frame, tracker)
        cv2.putText(frame, "Hotkeys: [R] Select New Wall Position | [N] Next Ad | [O] Occlusion | [L] Lighting | [Q] Quit",
                    (14, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)


def run_visualizer(source="0"):
    print(f"[INFO] Connecting to camera: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source '{source}'.")
        print("Please verify DroidCam Wi-Fi IP/Port or USB connection.")
        return

    tracker = WallAnchorTracker()
    engine = CricketAdEngine(ad_folder="assets", rotation_interval=8.0)

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, tracker.mouse_callback)

    print("\n=== SPATIAL WALL AD VISUALIZER (RAPTOR ENGINE) ===")
    if tracker.has_anchor:
        print("[READY] Saved wall position loaded!")
        print(" -> Whenever your camera points at that wall spot, the poster appears automatically.")
        print(" -> When you move the camera elsewhere, the poster hides automatically.")
        print(" -> Press 'R' anytime to pick a new wall spot.")
    else:
        print("[SETUP] Point your camera at the target wall (keep a corner/edge/switch in frame).")
        print(" -> Click the 4 corners where you want the poster placed.")
    print(" -> Hotkeys: [R] Re-select wall | [N] Next Ad | [O] Occlusion | [L] Lighting | [Q] Quit\n")

    prev_time = time.time()

    while True:
        ret, live_frame = cap.read()
        if not ret:
            print("[WARNING] Camera stream ended or interrupted.")
            break

        cur_time = time.time()
        fps = 1.0 / max(cur_time - prev_time, 1e-5)
        prev_time = cur_time

        tracked_corners, frozen_override = tracker.update(live_frame)
        display_frame = frozen_override if frozen_override is not None else live_frame.copy()

        if not tracker.has_anchor:
            tracker.draw_pinning_ui(display_frame)
        elif tracked_corners is not None:
            display_frame = engine.render_cricket_ad(display_frame, tracked_corners)

        draw_hud(display_frame, tracker, fps, engine)

        cv2.imshow(WINDOW_NAME, display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break
        elif key == ord(' '):
            tracker.toggle_freeze_for_pinning()
        elif key in (ord('r'), ord('R'), ord('c'), ord('C')):
            tracker.reset_anchor()
        elif key in (ord('n'), ord('N')):
            engine.next_ad()
            print("[INFO] Switched to next sponsor ad.")
        elif key in (ord('o'), ord('O')):
            engine.occlusion_enabled = not engine.occlusion_enabled
            print(f"[INFO] Person Occlusion {'ENABLED' if engine.occlusion_enabled else 'DISABLED'}")
        elif key in (ord('l'), ord('L')):
            engine.lighting_match_enabled = not engine.lighting_match_enabled
            print(f"[INFO] Wall Lighting Match {'ENABLED' if engine.lighting_match_enabled else 'DISABLED'}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Application closed.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        src = sys.argv[1]
        src = int(src) if src.isdigit() else src
    else:
        print("Select Connection:")
        print("1. DroidCam Wi-Fi (e.g. http://<PHONE_IP>:4747/video)")
        print("2. USB / Laptop Webcam (Index 0, 1...)")
        choice = input("Enter choice (1 or 2, default is 1): ").strip()

        if choice == "2":
            idx = input("Enter device index (default 0): ").strip()
            src = int(idx) if idx.isdigit() else 0
        else:
            phone_ip = input("Enter Phone IP from DroidCam app (e.g. 192.168.1.5): ").strip()
            port = input("Enter Port (default 4747): ").strip() or "4747"
            src = f"http://{phone_ip}:{port}/video"

    run_visualizer(source=src)
