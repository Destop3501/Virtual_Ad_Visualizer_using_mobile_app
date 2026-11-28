"""
Spatial Wall Anchor & Relocalization Engine (Raptor Sections 2 & 3).

How it works:
1. User pins 4 corners ONCE on a target physical spot on the wall.
   - Saves the Reference Frame (`anchor_data/reference_wall.png`) and the 4 corners (`anchor_data/wall_anchor.json`).
2. When the camera moves away from that wall spot:
   - Tracking drops cleanly and the poster AUTOMATICALLY HIDES.
3. Every time the camera comes back to that physical wall position:
   - Background `ORB + CLAHE + USAC_MAGSAC` + Structural ZNCC Relocalizer recognizes the wall landmarks,
     recovers the exact 3D perspective Homography `H_ref_to_live`, and AUTOMATICALLY SHOWS the poster
     anchored to that exact physical spot on the wall!
4. While viewing the wall:
   - Foreground `Pyramidal Lucas-Kanade Optical Flow` (with forward-backward consistency check to ignore
     people/hands moving in front of the wall) tracks camera pan/tilt/zoom at 30-60 FPS, while background
     Reference Matching continuously eliminates drift, and a `One-Euro Filter` eliminates hand-shake jitter.
"""

import os
import json
import math
import time
import threading
import cv2
import numpy as np


ANCHOR_DIR = "anchor_data"
ANCHOR_JSON = os.path.join(ANCHOR_DIR, "wall_anchor.json")
ANCHOR_IMAGE = os.path.join(ANCHOR_DIR, "reference_wall.png")


def order_points_clockwise(pts):
    """
    Orders 4 arbitrary 2D points into [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
    around their centroid so the quad is never twisted or upside-down.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    # Sort by y first to separate top 2 points from bottom 2 points
    y_sorted = pts[np.argsort(pts[:, 1])]
    top_two = y_sorted[:2]
    bot_two = y_sorted[2:]

    tl, tr = top_two[np.argsort(top_two[:, 0])]
    bl, br = bot_two[np.argsort(bot_two[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


class OneEuroFilter:
    """
    Broadcast-grade adaptive low-pass filter (Casiez et al., CHI 2012).
    Eliminates hand-shake jitter when stationary while keeping zero lag during fast camera pans.
    """
    def __init__(self, min_cutoff=1.4, beta=0.035, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x, t=None):
        x = np.asarray(x, dtype=np.float32)
        now = time.perf_counter() if t is None else float(t)

        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = now
            return x.copy()

        dt = max(now - self.t_prev, 1e-3)
        self.t_prev = now

        # Filtered derivative (speed of corner motion in pixels/sec)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        # Adaptive cutoff rises with motion speed
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = a_x * x + (1.0 - a_x) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat.copy()


def quad_signed_area(pts):
    """Signed shoelace area (positive for clockwise TL->TR->BR->BL in image coords)."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def quad_interior_angles_ok(pts, min_deg=20.0, max_deg=160.0):
    """Checks that all 4 interior angles of the projected quad are physically plausible."""
    for i in range(4):
        p_prev = pts[(i - 1) % 4]
        p_curr = pts[i]
        p_next = pts[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 8.0 or n2 < 8.0:
            return False
        cos_ang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        deg = math.degrees(math.acos(float(cos_ang)))
        if deg < min_deg or deg > max_deg:
            return False
    return True


def quad_screen_overlap_ratio(pts, fw, fh):
    """Fraction of the quad's bounding box that lies inside the camera viewport."""
    x_min, y_min = np.min(pts, axis=0)
    x_max, y_max = np.max(pts, axis=0)
    bw = max(x_max - x_min, 1.0)
    bh = max(y_max - y_min, 1.0)

    ix1 = max(0.0, float(x_min))
    iy1 = max(0.0, float(y_min))
    ix2 = min(float(fw), float(x_max))
    iy2 = min(float(fh), float(y_max))

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return ((ix2 - ix1) * (iy2 - iy1)) / (bw * bh)


def is_valid_projected_quad(pts, fw, fh, ref_area, min_overlap=0.10):
    """
    Validates that a projected 4-corner quad is convex, upright (non-flipped),
    realistically scaled, non-degenerate, and at least partially inside the camera view.
    """
    if pts is None or pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False

    pts_i32 = np.round(pts).astype(np.int32)
    if not cv2.isContourConvex(pts_i32):
        return False

    s_area = quad_signed_area(pts)
    if s_area <= 0:  # Flipped/mirrored quad
        return False

    if ref_area > 0:
        ratio = s_area / ref_area
        if ratio < 0.06 or ratio > 7.0:
            return False

    if not quad_interior_angles_ok(pts, min_deg=20.0, max_deg=160.0):
        return False

    if quad_screen_overlap_ratio(pts, fw, fh) < min_overlap:
        return False

    return True


class WallAnchorTracker:
    """
    Pins a poster to a physical real-world wall location and automatically shows/hides it
    whenever the mobile camera looks at or away from that wall location.
    """
    def __init__(self, anchor_dir=ANCHOR_DIR):
        self.anchor_dir = anchor_dir
        self.json_path = os.path.join(anchor_dir, "wall_anchor.json")
        self.img_path = os.path.join(anchor_dir, "reference_wall.png")

        # Feature extraction & matching (CLAHE + Multi-scale ORB + Cross-checked / Lowe BF)
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.orb = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8, fastThreshold=7)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # Reference Wall state
        self.has_anchor = False
        self.ref_frame_raw = None       # Original BGR reference image
        self.ref_corners_raw = None     # (4, 2) float32 on ref_frame_raw
        self.ref_bgr = None             # Resolution-adapted BGR reference image
        self.ref_gray_clahe = None      # Resolution-adapted CLAHE gray reference
        self.ref_thumb_grad = None      # (120, 160) gradient thumbnail for fast structural verification
        self.ref_corners = None         # (4, 2) float32 on adapted ref_bgr
        self.ref_area = 0.0
        self.ref_kp = None
        self.ref_des = None
        self.ref_landmark_count = 0

        # Pinning UI state (auto-freezes frame on first click so all 4 clicks align cleanly!)
        self.pin_points = []
        self.frozen_frame = None
        self.latest_live_frame = None
        self.cursor_pos = None

        # Live Tracking state
        self.is_tracking = False
        self.H_current = None           # Current 3x3 Homography (ref -> live)
        self.prev_gray = None
        self.lk_pts = None              # (N, 1, 2) float32 tracked scene keypoints
        self.corner_filter = OneEuroFilter(min_cutoff=1.5, beta=0.04, d_cutoff=1.0)
        self.frame_idx = 0
        self.last_inliers = 0

        # Asynchronous Relocalizer / Drift-Correction Thread state
        self._lock = threading.Lock()
        self._bg_busy = False
        self._H_since_bg = np.eye(3, dtype=np.float64)
        self._pending_reloc = None      # Tuple (H_ref_to_bg, inliers) produced by bg worker
        self._consecutive_reloc_misses = 0

        self.load_anchor()

    # ------------------------------------------------------------------
    # Persistence & Reference Feature Extraction
    # ------------------------------------------------------------------
    def _compute_grad_thumb(self, gray_img, size=(160, 120)):
        small = cv2.resize(gray_img, size, interpolation=cv2.INTER_AREA)
        gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        std = float(np.std(mag))
        if std > 1e-3:
            mag = (mag - float(np.mean(mag))) / std
        return mag

    def _prepare_reference_for_shape(self, target_h, target_w):
        """Scales reference image & corners to match the active camera stream resolution."""
        if self.ref_frame_raw is None or self.ref_corners_raw is None:
            return

        rh, rw = self.ref_frame_raw.shape[:2]
        if (rh, rw) != (target_h, target_w):
            sx = target_w / float(rw)
            sy = target_h / float(rh)
            self.ref_bgr = cv2.resize(self.ref_frame_raw, (target_w, target_h), interpolation=cv2.INTER_AREA)
            self.ref_corners = self.ref_corners_raw.copy()
            self.ref_corners[:, 0] *= sx
            self.ref_corners[:, 1] *= sy
        else:
            self.ref_bgr = self.ref_frame_raw.copy()
            self.ref_corners = self.ref_corners_raw.copy()

        self.ref_area = abs(quad_signed_area(self.ref_corners))
        gray = cv2.cvtColor(self.ref_bgr, cv2.COLOR_BGR2GRAY)
        self.ref_gray_clahe = self.clahe.apply(gray)
        self.ref_thumb_grad = self._compute_grad_thumb(self.ref_gray_clahe)
        self.ref_kp, self.ref_des = self.orb.detectAndCompute(self.ref_gray_clahe, None)
        self.ref_landmark_count = 0 if self.ref_kp is None else len(self.ref_kp)
        print(f"[ANCHOR] Prepared reference wall ({target_w}x{target_h}) with {self.ref_landmark_count} visual landmarks.")

    def load_anchor(self):
        """Loads saved Reference Wall image and 4 pinned corners if present on disk."""
        if os.path.exists(self.json_path) and os.path.exists(self.img_path):
            try:
                with open(self.json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                pts = order_points_clockwise(np.array(data["corners"], dtype=np.float32))
                img = cv2.imread(self.img_path)
                if img is not None and pts.shape == (4, 2):
                    self.ref_frame_raw = img
                    self.ref_corners_raw = pts
                    self._prepare_reference_for_shape(img.shape[0], img.shape[1])
                    self.has_anchor = True
                    print(f"[INFO] Loaded spatial wall anchor from '{self.anchor_dir}/'")
            except Exception as e:
                print(f"[WARNING] Failed to load wall anchor: {e}")

    def save_anchor(self, ref_frame, corners):
        """Saves Reference Wall image + 4 corners and immediately activates spatial tracking."""
        os.makedirs(self.anchor_dir, exist_ok=True)
        ordered = order_points_clockwise(corners)
        cv2.imwrite(self.img_path, ref_frame)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump({
                "corners": ordered.tolist(),
                "height": int(ref_frame.shape[0]),
                "width": int(ref_frame.shape[1]),
            }, f, indent=2)

        self.ref_frame_raw = ref_frame.copy()
        self.ref_corners_raw = ordered.copy()
        self._prepare_reference_for_shape(ref_frame.shape[0], ref_frame.shape[1])
        self.has_anchor = True
        self.pin_points = []
        self.frozen_frame = None

        # Immediately lock onto the reference frame we just captured
        self._initialize_tracking_from_homography(self.ref_gray_clahe, np.eye(3, dtype=np.float64))
        print(f"[SUCCESS] Wall position anchored ({self.ref_landmark_count} landmarks saved)!")
        if self.ref_landmark_count < 50:
            print("[TIP] Very plain wall view detected (<50 landmarks). Including a wall edge, corner, "
                  "switch, or frame in the camera view makes re-detection much stronger!")

    def reset_anchor(self):
        """Enters Pinning Mode so the user can select a new physical wall position."""
        with self._lock:
            self.has_anchor = False
            self.is_tracking = False
            self.H_current = None
            self.prev_gray = None
            self.lk_pts = None
            self.pin_points = []
            self.frozen_frame = None
            self._pending_reloc = None
            self.corner_filter.reset()
        print("\n[PINNING MODE] Aim your camera at the desired wall spot.")
        print(" -> Click 4 corners on the wall (frame auto-freezes on 1st click, or press SPACE to freeze).")
        print(" -> Right-click to undo the last point.\n")

    def toggle_freeze_for_pinning(self):
        """Allows freezing/unfreezing the camera view with SPACE before clicking 4 corners."""
        if not self.has_anchor:
            if self.frozen_frame is None and self.latest_live_frame is not None:
                self.frozen_frame = self.latest_live_frame.copy()
                self.pin_points = []
                print("[PINNING] Frame frozen! Click the 4 corners of the poster area on the wall.")
            else:
                self.frozen_frame = None
                self.pin_points = []
                print("[PINNING] Frame unfrozen (live preview resumed).")

    # ------------------------------------------------------------------
    # Mouse Interaction for Pinning on the Reference Wall
    # ------------------------------------------------------------------
    def mouse_callback(self, event, x, y, flags, param):
        self.cursor_pos = (int(x), int(y))
        if self.has_anchor:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            if self.frozen_frame is None:
                if self.latest_live_frame is None:
                    return
                # Freeze exact frame on 1st click so all 4 corners belong to the same Reference Frame
                self.frozen_frame = self.latest_live_frame.copy()

            if len(self.pin_points) < 4:
                self.pin_points.append([float(x), float(y)])
                print(f" -> Corner {len(self.pin_points)}/4 selected at ({x}, {y})")

                if len(self.pin_points) == 4:
                    ref_img = self.frozen_frame.copy()
                    pts = np.array(self.pin_points, dtype=np.float32)
                    self.save_anchor(ref_img, pts)

        elif event == cv2.EVENT_RBUTTONDOWN:
            if len(self.pin_points) > 0:
                self.pin_points.pop()
                print(f" -> Undid corner ({len(self.pin_points)}/4 remaining).")
                if len(self.pin_points) == 0:
                    self.frozen_frame = None

    # ------------------------------------------------------------------
    # Relocalization & Drift-Correction (ORB + USAC_MAGSAC + ZNCC Check)
    # ------------------------------------------------------------------
    def _match_frame_to_reference(self, gray_clahe):
        """
        Matches a CLAHE grayscale frame against the saved Reference Wall.
        Returns (H_ref_to_live, inlier_count) if the camera is looking at that wall spot,
        otherwise (None, 0).
        """
        if self.ref_des is None or len(self.ref_kp) < 12:
            return None, 0

        kp_live, des_live = self.orb.detectAndCompute(gray_clahe, None)
        if des_live is None or len(kp_live) < 12:
            return None, 0

        matches = self.bf.knnMatch(self.ref_des, des_live, k=2)
        good = []
        for pair in matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.78 * n.distance:
                    good.append(m)

        if len(good) < 14:
            return None, 0

        pts_ref = np.float32([self.ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_live = np.float32([kp_live[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(pts_ref, pts_live, cv2.USAC_MAGSAC, 4.5)
        if H is None or mask is None:
            return None, 0

        inliers = int(mask.ravel().sum())
        inlier_ratio = inliers / float(len(good))
        if inliers < 14 or (inliers < 22 and inlier_ratio < 0.20):
            return None, 0

        fh, fw = gray_clahe.shape[:2]
        proj_corners = cv2.perspectiveTransform(self.ref_corners.reshape(-1, 1, 2), H).reshape(4, 2)
        if not is_valid_projected_quad(proj_corners, fw, fh, self.ref_area, min_overlap=0.15):
            return None, 0

        # Fast structural verification: unwarp live frame back to reference space & check gradient ZNCC
        try:
            H_inv = np.linalg.inv(H)
            unwarped = cv2.warpPerspective(gray_clahe, H_inv, (fw, fh))
            # Check valid pixel coverage of unwarped view
            ones_unwarped = cv2.warpPerspective(
                np.full((fh, fw), 255, dtype=np.uint8), H_inv, (fw, fh)
            )
            valid_thumb = cv2.resize(ones_unwarped, (160, 120), interpolation=cv2.INTER_NEAREST) > 200
            if int(np.count_nonzero(valid_thumb)) > int(0.25 * 160 * 120):
                live_grad = self._compute_grad_thumb(unwarped)
                zncc = float(np.mean(self.ref_thumb_grad[valid_thumb] * live_grad[valid_thumb]))
                # Reject false geometric matches on a totally different scene
                if zncc < 0.14 and inliers < 35:
                    return None, 0
        except np.linalg.LinAlgError:
            return None, 0

        return H, inliers

    def _launch_bg_relocalizer(self, gray_clahe_copy):
        """Runs global reference matching asynchronously so main video FPS never drops."""
        with self._lock:
            if self._bg_busy:
                return
            self._bg_busy = True
            self._H_since_bg = np.eye(3, dtype=np.float64)

        def _worker():
            try:
                H_found, inliers = self._match_frame_to_reference(gray_clahe_copy)
                with self._lock:
                    self._pending_reloc = (H_found, inliers)
            finally:
                with self._lock:
                    self._bg_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Optical Flow Tracking Helpers
    # ------------------------------------------------------------------
    def _detect_scene_features(self, gray_clahe):
        """Detects crisp Shi-Tomasi corners across the scene for 60-FPS LK optical flow."""
        return cv2.goodFeaturesToTrack(
            gray_clahe,
            maxCorners=350,
            qualityLevel=0.01,
            minDistance=12,
            blockSize=7,
        )

    def _initialize_tracking_from_homography(self, gray_clahe, H_init):
        self.H_current = H_init.astype(np.float64)
        self.prev_gray = gray_clahe.copy()
        self.lk_pts = self._detect_scene_features(gray_clahe)
        self.is_tracking = True
        self._consecutive_reloc_misses = 0
        self.corner_filter.reset()

    def _drop_tracking(self):
        self.is_tracking = False
        self.H_current = None
        self.prev_gray = None
        self.lk_pts = None
        self.last_inliers = 0
        self.corner_filter.reset()

    def _step_optical_flow(self, gray_clahe):
        """
        Tracks scene motion from prev_gray -> gray_clahe using Forward-Backward Pyramidal LK
        Optical Flow + USAC_MAGSAC Homography. Returns True if lock remains valid.
        """
        if self.prev_gray is None or self.H_current is None:
            return False

        if self.lk_pts is None or len(self.lk_pts) < 60:
            self.lk_pts = self._detect_scene_features(self.prev_gray)
            if self.lk_pts is None or len(self.lk_pts) < 16:
                return False

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        pts_next, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray_clahe, self.lk_pts, None, **lk_params)
        if pts_next is None:
            return False

        # Backward check to reject moving people/hands occluding the wall!
        pts_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray_clahe, self.prev_gray, pts_next, None, **lk_params)
        if pts_back is None:
            return False

        fb_err = np.linalg.norm((self.lk_pts - pts_back).reshape(-1, 2), axis=1)
        valid = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < 1.5)

        good_prev = self.lk_pts[valid]
        good_next = pts_next[valid]

        if len(good_prev) < 14:
            return False

        H_delta, inlier_mask = cv2.findHomography(good_prev, good_next, cv2.USAC_MAGSAC, 3.0)
        if H_delta is None or inlier_mask is None:
            return False

        inliers = int(inlier_mask.ravel().sum())
        if inliers < 12:
            return False

        H_candidate = H_delta @ self.H_current
        fh, fw = gray_clahe.shape[:2]
        proj = cv2.perspectiveTransform(self.ref_corners.reshape(-1, 1, 2), H_candidate).reshape(4, 2)

        if not is_valid_projected_quad(proj, fw, fh, self.ref_area, min_overlap=0.08):
            return False

        self.H_current = H_candidate
        with self._lock:
            if self._bg_busy:
                self._H_since_bg = H_delta @ self._H_since_bg

        # Keep inlier points and replenish when sparse
        inlier_pts = good_next[inlier_mask.ravel() == 1].reshape(-1, 1, 2)
        if len(inlier_pts) < 120:
            fresh = self._detect_scene_features(gray_clahe)
            if fresh is not None:
                inlier_pts = fresh
        self.lk_pts = inlier_pts
        self.prev_gray = gray_clahe.copy()
        return True

    # ------------------------------------------------------------------
    # Main Per-Frame Update API
    # ------------------------------------------------------------------
    def update(self, frame, sync_reloc=False):
        """
        Processes a live camera frame.
        Returns:
            tracked_corners: (4, 2) float32 corners on `frame` when the anchored wall position
                             is in view, OR None when in Pinning Mode or pointing away!
            display_override: Frozen BGR frame if currently clicking corners in Pinning Mode, else None.
        """
        self.latest_live_frame = frame
        fh, fw = frame.shape[:2]

        # If not yet anchored, user is in Pinning Mode
        if not self.has_anchor:
            return None, (self.frozen_frame.copy() if self.frozen_frame is not None else None)

        # Ensure reference resolution matches live camera stream resolution
        if self.ref_bgr is None or self.ref_bgr.shape[:2] != (fh, fw):
            self._prepare_reference_for_shape(fh, fw)

        self.frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_clahe = self.clahe.apply(gray)

        # 1. Consume any completed background relocalization / drift-correction result
        pending = None
        with self._lock:
            if self._pending_reloc is not None:
                pending = self._pending_reloc
                H_Catchup = self._H_since_bg.copy()
                self._pending_reloc = None

        if pending is not None:
            H_reloc, reloc_inliers = pending
            if H_reloc is not None:
                H_synced = H_Catchup @ H_reloc
                proj_synced = cv2.perspectiveTransform(
                    self.ref_corners.reshape(-1, 1, 2), H_synced
                ).reshape(4, 2)

                if is_valid_projected_quad(proj_synced, fw, fh, self.ref_area, min_overlap=0.12):
                    self.last_inliers = reloc_inliers
                    self._consecutive_reloc_misses = 0
                    if not self.is_tracking:
                        # Camera returned to the saved wall spot! Lock on immediately!
                        self._initialize_tracking_from_homography(gray_clahe, H_synced)
                    else:
                        # Drift correction: smoothly fuse global reference lock into current Homography
                        self.H_current = H_synced
            else:
                self._consecutive_reloc_misses += 1
                # If global reference consistently confirms we're NOT on the reference wall anymore
                if self.is_tracking and self._consecutive_reloc_misses >= 6:
                    self._drop_tracking()

        # 2. Run foreground 60-FPS LK optical flow if currently locked onto the wall
        if self.is_tracking:
            ok = self._step_optical_flow(gray_clahe)
            if not ok:
                self._drop_tracking()

        # 3. Trigger relocalization / drift-check
        if sync_reloc:
            # Deterministic synchronous mode (useful for testing or single-step evaluation)
            H_sync, inl = self._match_frame_to_reference(gray_clahe)
            if H_sync is not None:
                self.last_inliers = inl
                self._consecutive_reloc_misses = 0
                if not self.is_tracking:
                    self._initialize_tracking_from_homography(gray_clahe, H_sync)
                else:
                    self.H_current = H_sync
            else:
                self._consecutive_reloc_misses += 1
                if self.is_tracking and self._consecutive_reloc_misses >= 6:
                    self._drop_tracking()
        else:
            # When SEARCHING: check as fast as background worker finishes; when TRACKING: drift-check every 8 frames
            if (not self.is_tracking) or (self.frame_idx % 8 == 0):
                self._launch_bg_relocalizer(gray_clahe.copy())

        # 4. Compute smoothed live poster corners if wall is currently visible
        if self.is_tracking and self.H_current is not None:
            raw_corners = cv2.perspectiveTransform(
                self.ref_corners.reshape(-1, 1, 2), self.H_current
            ).reshape(4, 2)

            if is_valid_projected_quad(raw_corners, fw, fh, self.ref_area, min_overlap=0.08):
                smoothed = self.corner_filter.filter(raw_corners)
                return smoothed, None
            else:
                self._drop_tracking()

        return None, None

    # ------------------------------------------------------------------
    # Pinning Mode UI Overlay
    # ------------------------------------------------------------------
    def draw_pinning_ui(self, frame):
        """Draws interactive corner guides when selecting the 4 wall corners."""
        h, w = frame.shape[:2]
        pts = self.pin_points

        # Draw already clicked points + connecting lines
        for i, pt in enumerate(pts):
            p_i = (int(pt[0]), int(pt[1]))
            cv2.circle(frame, p_i, 7, (0, 255, 0), -1)
            cv2.circle(frame, p_i, 11, (255, 255, 255), 2)
            cv2.putText(frame, f"P{i+1}", (p_i[0] + 12, p_i[1] - 8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0), 2)
            if i > 0:
                prev_i = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                cv2.line(frame, prev_i, p_i, (0, 255, 255), 2)

        # Rubber-band preview line to cursor
        if 0 < len(pts) < 4 and self.cursor_pos is not None:
            last_i = (int(pts[-1][0]), int(pts[-1][1]))
            cv2.line(frame, last_i, self.cursor_pos, (180, 255, 180), 1, cv2.LINE_AA)
            if len(pts) == 3:
                first_i = (int(pts[0][0]), int(pts[0][1]))
                cv2.line(frame, self.cursor_pos, first_i, (180, 255, 180), 1, cv2.LINE_AA)

        # Bottom instruction banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, h - 68), (w - 10, h - 10), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
        border_col = (0, 255, 0) if self.frozen_frame is not None else (0, 215, 255)
        cv2.rectangle(frame, (10, h - 68), (w - 10, h - 10), border_col, 2)

        freeze_tag = "[FROZEN FRAME]" if self.frozen_frame is not None else "[LIVE - Click 1st point or SPACE to freeze]"
        msg1 = f"{freeze_tag} Click 4 corners on the wall ({len(pts)}/4)"
        msg2 = "Right-Click: Undo point | SPACE: Freeze/Unfreeze | Tip: Keep wall edges/landmarks in view!"
        cv2.putText(frame, msg1, (22, h - 42), cv2.FONT_HERSHEY_DUPLEX, 0.56, (0, 255, 255), 1)
        cv2.putText(frame, msg2, (22, h - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1)
