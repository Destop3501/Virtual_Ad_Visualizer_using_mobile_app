# Virtual Ad Visualizer - Mobile Camera Setup

This guide explains how to connect your mobile phone camera to your laptop and stream the video feed into Python/OpenCV for the **Virtual Ad Visualizer** application.

---

## 📌 Important Note: DroidCam vs. EtchDroid

* **DroidCam**: The appropriate application for this project. It turns an Android or iOS device into a wireless or USB webcam for PC, streaming video via RTSP/HTTP/MJPEG or virtual device drivers.
* **EtchDroid**: An Android utility used to write operating system ISO and raw disk images to USB drives. It **does not** handle camera streaming or video capture.

---

## 📋 Prerequisites

1. **Python 3.8+** installed on your laptop.
2. Required Python libraries:
   ```bash
   pip install opencv-python numpy
   ```
3. A smartphone (Android or iOS) with the **DroidCam** app installed from the Google Play Store or Apple App Store.

---

## 🚀 Connection Methods

### Method 1: Direct Wi-Fi Stream (Recommended — No Laptop Client Required)

This method connects OpenCV directly to the HTTP stream hosted by the DroidCam app on your mobile device.

1. Connect your **phone** and **laptop** to the **same Wi-Fi network** (or connect your laptop to your phone's Wi-Fi hotspot).
2. Open the **DroidCam** app on your phone.
3. Note the connection details displayed on the screen:
   * **WiFi IP**: `http://<PHONE_IP>` (e.g., `192.168.1.15`)
   * **DroidCam Port**: `4747` (default)
4. Your direct video stream endpoint will be:
   ```text
   http://<PHONE_IP>:4747/video
   ```

---

### Method 2: DroidCam Windows Client (Virtual Webcam & USB)

This method registers a virtual camera driver in Windows, allowing OpenCV to access the phone as a standard webcam index (`0`, `1`, `2`, etc.).

1. **Install DroidCam Client for PC**:
   * Download the Windows client installer from [dev47apps.com](https://www.dev47apps.com/).
   * Complete the installation (includes the virtual webcam device driver).
2. **Connect via Wi-Fi**:
   * Open the DroidCam app on your phone and the DroidCam Client on your PC.
   * Enter the **Device IP** and **DroidCam Port** shown on your phone.
   * Check **Video** (and optionally **Audio**) and click **Start**.
3. **Connect via USB (Low Latency / Offline)**:
   * On your Android phone, enable **Developer Options** and turn on **USB Debugging**.
   * Connect your phone to your laptop using a USB data cable.
   * Open the DroidCam PC Client, switch to the **USB connection icon**, select your device from the dropdown, and click **Start**.

---

## 🏏 Cricket Match Virtual Ads on Your Wall (Raptor Architecture)

This project brings the broadcast technology used in cricket matches (such as IPL and ICC World Cups for virtual pitch and boundary ads) directly onto your room wall using your mobile camera.

### The 4 Pillars Implemented (from Raptor Architecture):

| Feature | Broadcast Cricket Technique | How It Works on Your Wall |
| :--- | :--- | :--- |
| **1. 3D Perspective Projection** | Section 3: Homography Transfer | Calculates $H = \text{cv2.findHomography}()$ so the ad adheres flatly to the wall with true perspective foreshortening. |
| **2. Player / Person Occlusion** | Section 5: Adaptive Chroma-Key | When a person walks or holds their hand/arm in front of the wall, **they stay in front of the ad** (the ad doesn't draw over them!). |
| **3. Lighting & Shadow Integration** | Section 4: CIELAB $L^*$ Match | The virtual ad samples real-world wall luminance. If a shadow is cast on the wall, it naturally falls on the virtual ad. |
| **4. Dynamic Sponsor Rotation** | Section 7: Rotating Ad Playlist | Auto-rotates sponsor ads every 8 seconds (or press `N` to switch), just like sponsor transitions during overs. |

---

## 📌 Spatial Wall Anchor & Relocalization (Auto Show When Looking at the Wall)

Implements **Sections 2 & 3 of the Raptor Broadcast Architecture** (`ORB + CLAHE + USAC_MAGSAC + Lucas-Kanade Optical Flow + One-Euro Filter`):

```
 1. Select Wall Spot ONCE               2. Point Camera Away             3. Return to That Wall Spot
 ┌───────────────────────────┐          ┌───────────────────────────┐    ┌───────────────────────────┐
 │ [Door]   P1───P2  [Switch]│          │                           │    │  [Door]  ┌─────┐ [Switch] │
 │          │     │          │   ───>   │   (Poster Automatically   │ ─> │          │ AD  │          │
 │          P4───P3          │          │         HIDDEN)           │    │          └─────┘          │
 └───────────────────────────┘          └───────────────────────────┘    └───────────────────────────┘
 Saves Reference Wall + 4 Corners        No false screen-stuck overlay    Recognizes landmarks & locks!
```

### How It Works:
1. **Reference Wall Anchor (`anchor_data/`)**: When you click 4 corners on your wall, the engine freezes the frame so all 4 points align cleanly, then saves both the **Reference Wall image** (`reference_wall.png`) and the **4 wall corners** (`wall_anchor.json`).
2. **Automatic Hide When Pointing Away**: When you pan or walk away from that physical wall spot, the poster **automatically disappears** instead of staying stuck on your screen.
3. **Automatic Re-Detection Every Time You Return**: A background thread matches live camera frames against the saved Reference Wall using `CLAHE + Multi-Scale ORB + USAC_MAGSAC` Homography + gradient structural verification. The instant your camera sees that wall spot again, it recovers the exact 3D perspective angle and **automatically displays the poster on that exact spot**.
4. **60 FPS Optical Flow + One-Euro Stabilization**: Forward-backward `Pyramidal Lucas-Kanade Optical Flow` tracks pan/tilt/zoom smoothly while rejecting moving hands/people in front of the wall, and a `One-Euro Filter` removes hand-shake jitter.

> **Tip for Best Recognition:** When selecting your wall spot, keep at least one natural room landmark in the camera frame (such as a wall corner, doorframe, ceiling/floor edge, switchboard, AC, or picture frame) so the camera has unique visual features to recognize that wall spot!

---

## 📌 Multi-Place Spatial Wall Anchor (Zero-Rotation Pasted Posters)

Implements **Multi-Place & Multi-Wall Anchoring** with **Zero-Rotation Wall Projection**:

* **Select Multiple Places (Same Wall or Different Walls)**: Left-click as many places as you want on a wall—or pan your phone to other walls around the room and stick posters there too! Each placed spot automatically shows its own sponsor banner.
* **Stays Stuck to the Wall Without Rotating or Changing Angle**: Tracks the exact 3D wall position `(cx, cy)` and camera distance across pan, tilt, zoom, and 30°+ side camera angles (`0.08–0.10 px` precision) while keeping every poster **strictly upright (`0.00°` rotation, `90.00°` corners)** so posters never tilt crookedly or twist.
* **Automatic Show / Hide**: Whichever wall spots are currently in your camera view appear automatically; spots on walls behind or outside the camera view hide automatically.

---

### How to Run:

```bash
# Using DroidCam Wi-Fi stream:
python main.py "http://<PHONE_IP>:4747/video"

# Or using USB / laptop webcam:
python main.py 0
```
*(Or simply run `python main.py` and follow the prompt).*

### Controls:
* **Left Mouse Click**: Stick a new poster at that wall position (click as many places as you want!).
* **Right Mouse Click** (on a poster) or **`U`**: Remove that poster (or undo the last placed poster).
* **`P`** or **`SPACE`**: Hide/Show the green placement cursor box for a clean broadcast view (in Broadcast View, **Double-Click** still sticks a new poster!).
* **`C`** or **`R`**: Clear **all** saved wall places to start fresh.
* **Mouse Scroll Wheel** or **`+` / `-`**: Resize posters larger or smaller.
* **`N`**: Rotate all placed spots to the next sponsor ad.
* **`O`**: Toggle Person Occlusion ON/OFF (hands/people stay in front of the posters).
* **`L`**: Toggle Real-World Lighting & Shadows ON/OFF.
* **`Q`** or **`ESC`**: Quit the visualizer.

### Customizing the Ads:
Drop any `.png` or `.jpg` banners into [`assets/`](assets/) and the engine will automatically rotate through them on the anchored wall spot.

---

## 🧪 Testing the Camera Feed (Raw Feed)

A camera test script [`tests/test_camera.py`](tests/test_camera.py) is included in this repository.

### Option A: Interactive Mode
Run the script without arguments and follow the interactive prompts:
```bash
python tests/test_camera.py
```

### Option B: Direct URL Argument (Method 1 - Wi-Fi)
Pass your phone's DroidCam stream URL directly:
```bash
python tests/test_camera.py "http://192.168.1.15:4747/video"
```
*(Replace `192.168.1.15` with your actual phone IP).*

### Option C: Device Index Argument (Method 2 - PC Client / USB)
If you connected via the DroidCam Windows Client:
```bash
# If your laptop has no internal webcam, use index 0:
python tests/test_camera.py 0

# If your laptop has a built-in webcam, DroidCam is usually index 1:
python tests/test_camera.py 1
```

> **To exit the camera feed:** Click on the video display window and press the **`q`** key.

---

## 🔧 Troubleshooting

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **`Could not open camera source` (Wi-Fi)** | Devices on different networks or firewall block | Ensure both phone and PC are on the same Wi-Fi subnet or mobile hotspot. Temporarily allow port `4747` through Windows Defender Firewall. |
| **Lag / High Latency on Wi-Fi** | Network congestion or 2.4 GHz interference | Use a 5 GHz Wi-Fi network, switch to phone hotspot, or use **Method 2 (USB Debugging)**. |
| **Black screen or wrong camera index** | OpenCV picked built-in laptop webcam | Try index `1`, `2`, or `3` instead of `0`. |
| **Stream drops when phone sleeps** | Background app battery restrictions | Keep the DroidCam app open in the foreground, or turn off battery optimization for DroidCam in phone settings. |
