"""
Virtual Ad Visualizer - Automatic Wall Detection & Poster Overlay
Fully automatic: When a wall is detected by the camera, the poster appears.
When the camera turns away from the wall, the poster disappears.
"""

import cv2
import time
import sys
import numpy as np
from src.plane_detector import WallDetector
from src.homography_warper import HomographyWarper

def draw_status(frame, wall_detected, fps):
    h, w = frame.shape[:2]
    
    # Semi-transparent top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 45), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    if wall_detected:
        status_text = "WALL DETECTED: AD POSTER ACTIVE"
        status_color = (0, 255, 0)   # Green
        cv2.circle(frame, (25, 22), 8, (0, 255, 0), -1)
    else:
        status_text = "SEARCHING FOR WALL SURFACE..."
        status_color = (0, 165, 255) # Orange
        cv2.circle(frame, (25, 22), 8, (0, 165, 255), -1)

    cv2.putText(frame, status_text, (45, 28), cv2.FONT_HERSHEY_DUPLEX, 0.65, status_color, 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 28), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, "Press 'Q' to quit", (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

def run_visualizer(source="0", poster_path="assets/sample_poster.png"):
    print(f"[INFO] Connecting to camera source: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera source '{source}'.")
        print("Please check your DroidCam connection (Wi-Fi IP/Port or USB cable).")
        return

    detector = WallDetector(smoothing_alpha=0.35, max_missing_frames=4)
    warper = HomographyWarper(poster_image_path=poster_path, poster_scale=0.5)

    print("\n[READY] Camera started!")
    print("-> Point camera at a wall: Wall space is highlighted in GREEN.")
    print("-> Ad poster is placed in the MIDDLE of the wall at 50% size.")
    print("-> Point camera away: Ad poster and wall highlight will hide automatically.")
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

        # Automatically detect wall surface
        wall_corners = detector.detect_wall(frame)

        # If wall is detected, highlight wall in green and overlay poster at 50% center size
        wall_detected = wall_corners is not None
        if wall_detected:
            frame = warper.overlay_poster_on_wall(frame, wall_corners)

        # Draw clean status bar
        draw_status(frame, wall_detected, fps)

        cv2.imshow("Virtual Ad Visualizer - Auto Wall Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):  # 'q' or ESC
            break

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
        print("2. USB / Webcam Device Index (0, 1, 2...)")
        choice = input("Enter choice (1 or 2, default is 1): ").strip()
        
        if choice == "2":
            idx = input("Enter device index (default 0): ").strip()
            src = int(idx) if idx.isdigit() else 0
        else:
            phone_ip = input("Enter Phone IP from DroidCam app (e.g. 192.168.1.5): ").strip()
            port = input("Enter Port (default 4747): ").strip() or "4747"
            src = f"http://{phone_ip}:{port}/video"

    run_visualizer(source=src)
