"""
Virtual Ad Visualizer - Broadcast Cricket Match Style
Pinned Wall Position Engine:
- Click 4 corners once to PIN the ad on the wall.
- The poster FULLY fills that pinned square.
- Remembers and shows the poster in that exact position every time!
- Person occlusion (hands/body stay in front) and lighting integration.
"""

import cv2
import time
import sys
import numpy as np
from src.wall_pinner import WallPinner
from src.cricket_ad_engine import CricketAdEngine

WINDOW_NAME = "Cricket Match Virtual Ads - Wall Visualizer"

def draw_hud(frame, pinner, fps, engine):
    h, w = frame.shape[:2]

    # Semi-transparent top broadcast bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (12, 12, 12), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

    # Pin status
    if pinner.is_pinned:
        cv2.circle(frame, (25, 25), 8, (0, 255, 0), -1)
        status_text = "WALL POSITION PINNED (ACTIVE)"
        status_color = (0, 255, 0)
    else:
        cv2.circle(frame, (25, 25), 8, (0, 215, 255), -1)
        status_text = f"PINNING CORNERS ({len(pinner.points)}/4)"
        status_color = (0, 215, 255)

    cv2.putText(frame, status_text, (45, 29), cv2.FONT_HERSHEY_DUPLEX, 0.55, status_color, 1)

    # Active Sponsor Ad info
    ad_name, _ = engine.get_current_ad()
    cv2.putText(frame, f"AD: {ad_name}", (350, 29), cv2.FONT_HERSHEY_DUPLEX, 0.52, (255, 255, 255), 1)

    # Occlusion status
    occ_str = "ON" if engine.occlusion_enabled else "OFF"
    cv2.putText(frame, f"OCCLUSION: {occ_str} [O]", (w - 270, 29), cv2.FONT_HERSHEY_DUPLEX, 0.48, (0, 255, 255), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 85, 29), cv2.FONT_HERSHEY_DUPLEX, 0.52, (0, 255, 0), 1)

    # Bottom helper bar
    if pinner.is_pinned:
        cv2.putText(frame, "Hotkeys: [R] Re-pin Position | [N] Next Ad | [O] Person Occlusion | [Q] Quit",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)

def run_visualizer(source="0"):
    print(f"[INFO] Connecting to camera: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source '{source}'.")
        print("Please check DroidCam Wi-Fi IP/Port or USB connection.")
        return

    pinner = WallPinner()
    engine = CricketAdEngine(ad_folder="assets", rotation_interval=8.0)

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, pinner.mouse_callback)

    print("\n--- CRICKET BROADCAST VIRTUAL AD ENGINE ---")
    if pinner.is_pinned:
        print("[STATUS] Loaded existing pinned wall position!")
        print("-> The ad is FULLY placed inside the pinned square every time.")
        print("-> Press 'R' at any time to Re-pin to a new wall position.")
    else:
        print("[STATUS] No pinned position yet.")
        print("-> Click 4 corners on the wall: 1. Top-Left, 2. Top-Right, 3. Bottom-Right, 4. Bottom-Left")
    print("-> Press 'O' to toggle Person Occlusion.")
    print("-> Press 'N' to skip to next sponsor ad.")
    print("-> Press 'Q' or 'ESC' to exit.\n")

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Frame capture interrupted.")
            break

        cur_time = time.time()
        fps = 1.0 / max((cur_time - prev_time), 1e-5)
        prev_time = cur_time

        # If pinned, render the ad FULLY inside that pinned square
        if pinner.is_pinned and pinner.pinned_corners is not None:
            frame = engine.render_cricket_ad(frame, pinner.pinned_corners)
        else:
            # Draw interactive clicking UI while selecting points
            pinner.draw_pinning_ui(frame)

        draw_hud(frame, pinner, fps, engine)

        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('r'), ord('R'), ord('c'), ord('C')):
            pinner.reset_pinning()
        elif key in (ord('n'), ord('N')):
            engine.next_ad()
            print("Switched to next sponsor ad.")
        elif key in (ord('o'), ord('O')):
            engine.occlusion_enabled = not engine.occlusion_enabled
            state = "ENABLED" if engine.occlusion_enabled else "DISABLED"
            print(f"Person Occlusion {state}")
        elif key in (ord('l'), ord('L')):
            engine.lighting_match_enabled = not engine.lighting_match_enabled
            state = "ENABLED" if engine.lighting_match_enabled else "DISABLED"
            print(f"Lighting & Shadow Match {state}")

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
