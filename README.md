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

## 📌 Pinned Wall Position — 100% Full Poster Placement

This system uses the operator pin-down method from **Section 2 & 3 of the Raptor Broadcast Architecture**:

```
 1. Click 4 Corners on Wall:       2. Poster Fully Fills the Square:
    P1 (Top-Left) ─── P2 (Top-Right)      ┌─────────────────────────────┐
         │                 │              │                             │
         │                 │       ───>   │      CRICKET AD POSTER      │
         │                 │              │      (100% FULL SQUARE)     │
    P4 (Bot-Left) ─── P3 (Bot-Right)      └─────────────────────────────┘
                                          Saved to: pinned_ad_position.json
```

### Features:
1. **Full Poster in the Pinned Square**: The poster completely fills the pinned 4-corner boundary.
2. **Persistent Position**: The 4 corners are saved to `pinned_ad_position.json`. Every time you run the application, the poster immediately displays in that exact position without needing to re-pin.
3. **Player / Person Occlusion Active**: If you or anyone walks or waves your hand in front of the pinned wall square, **your body/hand stays in FRONT of the ad**!
4. **Re-pin Anytime**: Press **`R`** to clear and click 4 new corners anywhere on your wall.

---

### How to Run:

```bash
# Using DroidCam Wi-Fi stream:
python main.py "http://<PHONE_IP>:4747/video"

# Or using USB / laptop webcam:
python main.py 0
```

### Controls:
* **Left Mouse Click**: Click 4 points on the wall (1. Top-Left $\to$ 2. Top-Right $\to$ 3. Bottom-Right $\to$ 4. Bottom-Left).
* **`R`**: Reset and Re-pin the wall position.
* **`N`**: Switch to the next rotating sponsor ad.
* **`O`**: Toggle Person Occlusion ON/OFF.
* **`L`**: Toggle Real-World Lighting & Shadows ON/OFF.
* **`Q`** or **`ESC`**: Quit the visualizer.

### How to Run:

```bash
# Using DroidCam Wi-Fi stream:
python main.py "http://<PHONE_IP>:4747/video"

# Or using USB / default webcam index:
python main.py 0
```
*(Or simply run `python main.py` and enter the IP displayed in your DroidCam app).*

### Controls:
* **`Q`** or **`ESC`**: Quit the visualizer.

### Customizing the Poster:
Replace [`assets/sample_poster.png`](assets/sample_poster.png) with your own advertisement banner (JPG or PNG) to display your custom poster.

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
