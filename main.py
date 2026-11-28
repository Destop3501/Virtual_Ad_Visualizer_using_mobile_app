"""
Virtual Ad Visualizer - 1-Click Spatial Wall Anchor (SIFT + Watermark-Masked Tracking)

Workflow:
1. Move your mouse over the live wall feed and CLICK JUST ONCE where you want the poster!
   - Scroll wheel or [+] / [-] resizes the poster anytime.
   - Automatically ignores DroidCam / camera-app watermarks ("using droidcam.app").
2. Move your mobile camera freely around the room:
   - Pointing AWAY from that wall spot -> Poster AUTOMATICALLY HIDES.
   - Coming BACK to that wall spot -> Recognizes real room landmarks (even a single wall socket!)
     and AUTOMATICALLY SHOWS the poster in that exact wall position!
"""

import sys
import time
import cv2
import numpy as np
from src.wall_anchor_tracker import WallAnchorTracker
from src.cricket_ad_engine import CricketAdEngine

WINDOW_NAME = "Virtual Ad Visualizer - 1-Click Wall Anchor"


def draw_reference_pip(frame, tracker):
    """
    Shows a small picture-in-picture preview of the saved target wall in the corner
    whenever the camera is pointing away and scanning for the wall.
    """
    if tracker.ref_bgr_full is None or tracker.ref_corners_full is None:
        return

    fh, fw = frame.shape[:2]
    pip_w, pip_h = 150, 100
    if fw < 360 or fh < 260:
        return

    rh, rw = tracker.ref_bgr_full.shape[:2]
    pip = cv2.resize(tracker.ref_bgr_full, (pip_w, pip_h), interpolation=cv2.INTER_AREA)

    c = np.mean(tracker.ref_corners_full, axis=0, keepdims=True)
    scaled_full = c + (tracker.ref_corners_full - c) * tracker.poster_scale_factor
    scaled_pts = scaled_full.copy()
    scaled_pts[:, 0] *= pip_w / float(rw)
    scaled_pts[:, 1] *= pip_h / float(rh)
    cv2.polylines(pip, [np.round(scaled_pts).astype(np.int32)], True, (0, 255, 0), 2)

    x1 = fw - pip_w - 14
    y1 = fh - pip_h - 36
    frame[y1:y1 + pip_h, x1:x1 + pip_w] = pip
    cv2.rectangle(frame, (x1, y1), (x1 + pip_w, y1 + pip_h), (0, 165, 255), 2)
    cv2.putText(frame, "SAVED WALL SPOT", (x1 + 6, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)


def draw_hud(frame, tracker, fps, engine):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (12, 12, 12), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    if not tracker.has_anchor:
        dot_color = (0, 215, 255)
        if tracker.single_click_mode:
            status_text = "CLICK ONCE ON WALL TO PLACE POSTER"
        else:
            status_text = f"CLICK 4 WALL CORNERS ({len(tracker.pin_points)}/4)"
    elif tracker.is_tracking:
        dot_color = (0, 255, 0)
        status_text = "WALL POSITION LOCKED: AD LIVE"
    else:
        dot_color = (0, 165, 255)
        status_text = "SEARCHING FOR SAVED WALL SPOT..."

    cv2.circle(frame, (22, 25), 8, dot_color, -1)
    cv2.putText(frame, status_text, (38, 30), cv2.FONT_HERSHEY_DUPLEX, 0.54, dot_color, 1, cv2.LINE_AA)

    if tracker.has_anchor:
        ad_name, _ = engine.get_current_ad()
        occ_str = "ON" if engine.occlusion_enabled else "OFF"
        if w >= 800:
            cv2.putText(frame, f"AD: {ad_name}", (410, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(frame, f"OCCLUSION:{occ_str}", (w - 240, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, f"FPS:{fps:.0f}", (w - 82, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 255, 0), 1, cv2.LINE_AA)

    if tracker.has_anchor:
        if not tracker.is_tracking:
            draw_reference_pip(frame, tracker)
        cv2.putText(
            frame,
            "Hotkeys: [R] Pick New Spot (1-Click) | [+/-] Size | [N] Next Ad | [O] Occlusion | [L] Lighting | [Q] Quit",
            (14, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA
        )


def run_visualizer(source="0"):
    print(f"[INFO] Connecting to camera: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source '{source}'.")
        print("Please verify DroidCam Wi-Fi IP/Port or USB connection.")
        return

    engine = CricketAdEngine(ad_folder="assets", rotation_interval=8.0)
    _, first_ad = engine.get_current_ad()
    aspect = first_ad.shape[1] / float(max(first_ad.shape[0], 1))
    tracker = WallAnchorTracker(poster_aspect=aspect)

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, tracker.mouse_callback)

    print("\n=== 1-CLICK SPATIAL WALL AD VISUALIZER ===")
    if tracker.has_anchor:
        print("[READY] Loaded your saved wall position (DroidCam watermark auto-masked)!")
        print(" -> Point at your saved wall spot -> Poster appears automatically.")
        print(" -> Press 'R' anytime to pick a new spot with JUST 1 CLICK!")
    else:
        print("[SETUP] Hover your mouse over the wall and LEFT-CLICK ONCE to place the poster!")
        print(" -> Scroll wheel or [+] / [-] adjusts poster size.")
    print(" -> Hotkeys: [R] Re-pick spot | [+/-] Resize | [N] Next Ad | [O] Occlusion | [Q] Quit\n")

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
        elif key == ord('4'):
            tracker.toggle_selection_mode()
        elif key in (ord('+'), ord('=')):
            tracker.adjust_poster_size(1.10)
        elif key in (ord('-'), ord('_')):
            tracker.adjust_poster_size(0.91)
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
