"""
Virtual Ad Visualizer - Broadcast Cricket Match Style
Implements the Raptor Architecture:
- Perspective Homography Projection (Section 3)
- Real Wall Lighting & Shadow Transfer (Section 4)
- Player / Person Occlusion Masking (Section 5)
- Dynamic Sponsor Ad Rotation (Section 7)
"""

import cv2
import time
import sys
import numpy as np
from src.plane_detector import WallDetector
from src.cricket_ad_engine import CricketAdEngine

def draw_broadcast_hud(frame, wall_detected, fps, engine):
    h, w = frame.shape[:2]
    
    # Semi-transparent top broadcast bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (12, 12, 12), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

    # Wall Status
    if wall_detected:
        cv2.circle(frame, (25, 20), 8, (0, 255, 0), -1)
        status_text = "WALL DETECTED: AD LIVE"
        status_color = (0, 255, 0)
    else:
        cv2.circle(frame, (25, 20), 8, (0, 165, 255), -1)
        status_text = "SEARCHING FOR WALL..."
        status_color = (0, 165, 255)

    cv2.putText(frame, status_text, (42, 25), cv2.FONT_HERSHEY_DUPLEX, 0.55, status_color, 1)

    # Active Sponsor Ad info
    ad_name, _ = engine.get_current_ad()
    cv2.putText(frame, f"SPONSOR: {ad_name}", (300, 25), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1)

    # Occlusion & Lighting status
    occ_str = "ON" if engine.occlusion_enabled else "OFF"
    cv2.putText(frame, f"OCCLUSION: {occ_str} [O]", (w - 280, 25), cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 255, 255), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 95, 25), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 0), 1)

    # Sub-controls help line at the bottom
    cv2.putText(frame, "Hotkeys: [N] Next Ad | [O] Toggle Person Occlusion | [L] Toggle Lighting | [Q] Quit",
                (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)

def run_cricket_ad_visualizer(source="0"):
    print(f"[INFO] Connecting to camera: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source '{source}'.")
        print("Please check DroidCam Wi-Fi IP/Port or USB connection.")
        return

    detector = WallDetector(smoothing_alpha=0.35, max_missing_frames=4)
    engine = CricketAdEngine(ad_folder="assets", rotation_interval=8.0, poster_scale=0.5)

    print("\n--- CRICKET BROADCAST VIRTUAL AD ACTIVE ---")
    print("-> Wall space is highlighted in GREEN.")
    print("-> Ad poster is placed in the CENTER at 50% size.")
    print("-> Player Occlusion: Walk or wave your hand in front of the ad — your hand stays in FRONT!")
    print("-> Lighting Match: Real shadows on the wall appear naturally on the ad.")
    print("-> Auto-Rotates sponsor ads every 8 seconds (or press 'N' for next ad).")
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

        # Automatic wall detection
        wall_corners = detector.detect_wall(frame)
        wall_detected = wall_corners is not None

        if wall_detected:
            # Render with Cricket Broadcast engine (Homography + Occlusion + Lighting)
            frame = engine.render_cricket_ad(frame, wall_corners)

        draw_broadcast_hud(frame, wall_detected, fps, engine)

        cv2.imshow("Cricket Match Virtual Ads - Wall Visualizer", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('n'), ord('N')):
            engine.next_ad()
            print("Switched to next sponsor ad.")
        elif key in (ord('o'), ord('O')):
            engine.occlusion_enabled = not engine.occlusion_enabled
            state = "ENABLED" if engine.occlusion_enabled else "DISABLED"
            print(f"Player Occlusion {state}")
        elif key in (ord('l'), ord('L')):
            engine.lighting_match_enabled = not engine.lighting_match_enabled
            state = "ENABLED" if engine.lighting_match_enabled else "DISABLED"
            print(f"Lighting & Shadow Matching {state}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera closed.")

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

    run_cricket_ad_visualizer(source=src)
