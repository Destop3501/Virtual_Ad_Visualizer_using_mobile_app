"""
Spatial Wall Anchor & Relocalization Engine (1-Click Position + SIFT + Watermark Masking).

Fixes the two core real-world mobile camera challenges:
1. 1-Click Single Position Selection:
   - Hover mouse to preview the poster rectangle on the wall (scroll wheel or +/- to resize).
   - Left-click JUST ONCE on the target spot -> saves Reference Wall + Poster Anchor!
2. Exact Position Recognition on Smooth Indoor Walls (DroidCam / Webcam):
   - Automatically masks out stationary camera-app watermarks (such as "using droidcam.app")
     so they never hijack feature matching or optical flow.
   - Uses scale-invariant SIFT + CLAHE in a background relocalizer thread, with adaptive
     geometry: full 8-DOF Perspective Homography when landmarks span the scene, seamlessly
     switching to 4-DOF Similarity (X, Y, Zoom, Rotation) when only a single small landmark
     (e.g., one wall socket or corner) is visible!
   - Tracks at 60 FPS using Forward-Backward Pyramidal Lucas-Kanade Optical Flow + One-Euro Filter.
"""

import os
import json
import math
import time
import threading
import cv2
import numpy as np


ANCHOR_DIR = "anchor_data"


def order_points_clockwise(pts):
    """Orders 4 points into [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    y_sorted = pts[np.argsort(pts[:, 1])]
    top_two = y_sorted[:2]
    bot_two = y_sorted[2:]
    tl, tr = top_two[np.argsort(top_two[:, 0])]
    bl, br = bot_two[np.argsort(bot_two[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def make_box_around_center(cx, cy, box_w, box_h):
    """Creates a [TL, TR, BR, BL] float32 quad centered at (cx, cy)."""
    hw = box_w * 0.5
    hh = box_h * 0.5
    return np.array([
        [cx - hw, cy - hh],
        [cx + hw, cy - hh],
        [cx + hw, cy + hh],
        [cx - hw, cy + hh],
    ], dtype=np.float32)


def build_watermark_exclusion_mask(gray_img):
    """
    Builds a feature mask (255 = valid scene, 0 = excluded overlay/watermark) that blocks:
    1. Known DroidCam watermark band ("using droidcam.app").
    2. Sharp bright digital overlay text (timestamps, app logos) burned onto the video stream,
       while preserving real room features (wall sockets, frames, furniture, corners).
    """
    h, w = gray_img.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)

    # Exclude 4px border artifacts
    mask[:4, :] = 0
    mask[-4:, :] = 0
    mask[:, :4] = 0
    mask[:, -4:] = 0

    # 1. Known DroidCam free-version watermark region ("using droidcam.app")
    mask[int(0.62 * h):int(0.74 * h), int(0.06 * w):int(0.56 * w)] = 0

    # 2. Auto-detect crisp bright overlay text characters anywhere else on screen
    k_top = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    tophat = cv2.morphologyEx(gray_img, cv2.MORPH_TOPHAT, k_top)
    bright_text = ((tophat > 42) & (gray_img > 200)).astype(np.uint8) * 255
    if np.any(bright_text):
        k_word = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 9))
        text_bars = cv2.dilate(bright_text, k_word, iterations=1)
        mask[text_bars > 0] = 0

    return mask


class OneEuroFilter:
    """Adaptive low-pass filter eliminating stationary jitter with zero pan lag."""
    def __init__(self, min_cutoff=1.3, beta=0.035, d_cutoff=1.0):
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

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = a_x * x + (1.0 - a_x) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat.copy()


def quad_signed_area(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def quad_interior_angles_ok(pts, min_deg=25.0, max_deg=155.0):
    for i in range(4):
        v1 = pts[(i - 1) % 4] - pts[i]
        v2 = pts[(i + 1) % 4] - pts[i]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 6.0 or n2 < 6.0:
            return False
        cos_ang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        deg = math.degrees(math.acos(float(cos_ang)))
        if deg < min_deg or deg > max_deg:
            return False
    return True


def quad_screen_overlap_ratio(pts, fw, fh):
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
    if pts is None or pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False
    if not cv2.isContourConvex(np.round(pts).astype(np.int32)):
        return False
    s_area = quad_signed_area(pts)
    if s_area <= 0:
        return False
    if ref_area > 0:
        ratio = s_area / ref_area
        if ratio < 0.08 or ratio > 6.5:
            return False
    if not quad_interior_angles_ok(pts):
        return False
    if quad_screen_overlap_ratio(pts, fw, fh) < min_overlap:
        return False
    return True


def is_plausible_similarity_matrix(M):
    """Checks 2x3 PartialAffine matrix for realistic camera zoom (0.38x..2.7x) & tilt (<45 deg)."""
    if M is None or M.shape != (2, 3) or not np.all(np.isfinite(M)):
        return False
    a, b = float(M[0, 0]), float(M[1, 0])
    scale = math.hypot(a, b)
    angle_deg = abs(math.degrees(math.atan2(b, a)))
    return (0.38 <= scale <= 2.7) and (angle_deg <= 45.0)


def estimate_adaptive_transform(pts_src, pts_dst, tw, th, ref_corners_track, ref_area_track):
    """
    Adaptive geometric solver:
    - Uses full 8-DOF Perspective Homography when inliers are plentiful (>=22) AND well-spread
      across both axes of the scene (avoiding wild extrapolation across blank walls).
    - Automatically uses 4-DOF Similarity (X, Y, Scale/Zoom, Rotation) when landmarks are
      sparse or localized (such as a single wall socket or picture corner!), keeping the
      poster position exact without skewing!
    Returns (H_3x3, inlier_mask_bool, inlier_count) or (None, None, 0).
    """
    pts_src = np.asarray(pts_src, dtype=np.float32).reshape(-1, 2)
    pts_dst = np.asarray(pts_dst, dtype=np.float32).reshape(-1, 2)
    if len(pts_src) < 6:
        return None, None, 0

    # First compute robust 4-DOF Similarity (never explodes on collinear/clustered landmarks)
    M_sim, mask_sim = cv2.estimateAffinePartial2D(
        pts_src, pts_dst, method=cv2.RANSAC, ransacReprojThreshold=4.2, maxIters=2000, confidence=0.995
    )
    H_sim = None
    inl_sim = 0
    mask_sim_b = None
    if M_sim is not None and mask_sim is not None and is_plausible_similarity_matrix(M_sim):
        mask_sim_b = mask_sim.ravel() == 1
        inl_sim = int(np.count_nonzero(mask_sim_b))
        H_cand = np.vstack([M_sim, [0.0, 0.0, 1.0]]).astype(np.float64)
        proj_sim = cv2.perspectiveTransform(ref_corners_track.reshape(-1, 1, 2), H_cand).reshape(4, 2)
        if is_valid_projected_quad(proj_sim, tw, th, ref_area_track, min_overlap=0.08):
            H_sim = H_cand

    # Check spatial spread of inliers to decide whether 8-DOF Homography is well-conditioned
    if len(pts_src) >= 22:
        H_hom, mask_hom = cv2.findHomography(pts_src, pts_dst, cv2.USAC_MAGSAC, 4.0)
        if H_hom is not None and mask_hom is not None:
            mask_hom_b = mask_hom.ravel() == 1
            inl_hom = int(np.count_nonzero(mask_hom_b))
            if inl_hom >= 22:
                inlier_pts = pts_src[mask_hom_b]
                spread_x = float(np.ptp(inlier_pts[:, 0])) / float(tw)
                spread_y = float(np.ptp(inlier_pts[:, 1])) / float(th)
                if spread_x >= 0.28 and spread_y >= 0.25:
                    proj_hom = cv2.perspectiveTransform(
                        ref_corners_track.reshape(-1, 1, 2), H_hom
                    ).reshape(4, 2)
                    if is_valid_projected_quad(proj_hom, tw, th, ref_area_track, min_overlap=0.08):
                        return H_hom.astype(np.float64), mask_hom_b, inl_hom

    if H_sim is not None:
        return H_sim, mask_sim_b, inl_sim

    return None, None, 0


class WallAnchorTracker:
    """
    1-Click Spatial Wall Anchor & Relocalization Engine.
    """
    TRACK_WIDTH = 640

    def __init__(self, anchor_dir=ANCHOR_DIR, poster_aspect=1.5):
        self.anchor_dir = anchor_dir
        self.json_path = os.path.join(anchor_dir, "wall_anchor.json")
        self.img_path = os.path.join(anchor_dir, "reference_wall.png")
        self.poster_aspect = float(poster_aspect)  # width / height of preview box

        # Scale-invariant SIFT + CLAHE (thrives on blurry low-light DroidCam indoor streams)
        self.clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
        self.sift = cv2.SIFT_create(nfeatures=950, contrastThreshold=0.012, edgeThreshold=14)
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        # Saved Reference Wall state
        self.has_anchor = False
        self.ref_frame_raw = None           # Full-res BGR reference image
        self.ref_corners_raw = None         # (4, 2) float32 on ref_frame_raw
        self.poster_scale_factor = 1.0      # Live adjustable +/- scale around anchored center

        # Tracking-resolution (640 x track_h) internal state
        self.track_w = self.TRACK_WIDTH
        self.track_h = 360
        self.ref_bgr_full = None            # Full-res adapted to current camera stream
        self.ref_corners_full = None        # (4, 2) in current full-res camera stream
        self.ref_gray_track = None          # (track_h, track_w) CLAHE gray
        self.ref_mask_track = None          # Watermark exclusion mask on reference
        self.ref_corners_track = None       # (4, 2) in (track_w, track_h)
        self.ref_area_track = 0.0
        self.ref_kp = None
        self.ref_des = None
        self.ref_landmark_count = 0

        # 1-Click Selection UI state (plus optional 4-corner mode via '4' key)
        self.single_click_mode = True
        self.box_Scale_ui = 0.24            # Default poster width = 24% of frame width
        self.pin_points = []
        self.frozen_frame = None
        self.latest_live_frame = None
        self.cursor_pos = None
        self.live_preview_landmarks = []    # Real landmark dots shown during setup

        # Live Tracking state
        self.is_tracking = False
        self.H_current = None               # 3x3 transform in tracking-res space
        self.prev_gray_track = None
        self.prev_mask_track = None
        self.lk_pts = None
        self.corner_filter = OneEuroFilter(min_cutoff=1.3, beta=0.035, d_cutoff=1.0)
        self.frame_idx = 0
        self.last_inliers = 0

        # Background Relocalizer worker state
        self._lock = threading.Lock()
        self._bg_busy = False
        self._H_since_bg = np.eye(3, dtype=np.float64)
        self._pending_reloc = None
        self._consecutive_reloc_misses = 0

        self.load_anchor()

    # ------------------------------------------------------------------
    # Coordinate & Resolution Helpers
    # ------------------------------------------------------------------
    def _scaled_ref_corners_track(self):
        """Returns reference corners scaled around their center by poster_scale_factor."""
        c = np.mean(self.ref_corners_track, axis=0, keepdims=True)
        return c + (self.ref_corners_track - c) * self.poster_scale_factor

    def adjust_poster_size(self, delta_factor):
        """Resizes the poster (both in Selection Mode and after Anchoring!)."""
        if not self.has_anchor:
            self.box_Scale_ui = float(np.clip(self.box_Scale_ui * delta_factor, 0.08, 0.65))
        else:
            self.poster_scale_factor = float(np.clip(self.poster_scale_factor * delta_factor, 0.35, 2.5))
            self.corner_filter.reset()

    def _prepare_reference_for_stream(self, stream_h, stream_w):
        if self.ref_frame_raw is None or self.ref_corners_raw is None:
            return

        rh, rw = self.ref_frame_raw.shape[:2]
        if (rh, rw) != (stream_h, stream_w):
            self.ref_bgr_full = cv2.resize(self.ref_frame_raw, (stream_w, stream_h), interpolation=cv2.INTER_AREA)
            self.ref_corners_full = self.ref_corners_raw.copy()
            self.ref_corners_full[:, 0] *= stream_w / float(rw)
            self.ref_corners_full[:, 1] *= stream_h / float(rh)
        else:
            self.ref_bgr_full = self.ref_frame_raw.copy()
            self.ref_corners_full = self.ref_corners_raw.copy()

        self.track_w = self.TRACK_WIDTH
        self.track_h = max(180, int(round(stream_h * (self.track_w / float(stream_w)))))

        sx = self.track_w / float(stream_w)
        sy = self.track_h / float(stream_h)
        self.ref_corners_track = self.ref_corners_full.copy()
        self.ref_corners_track[:, 0] *= sx
        self.ref_corners_track[:, 1] *= sy
        self.ref_area_track = abs(quad_signed_area(self.ref_corners_track))

        ref_small_bgr = cv2.resize(self.ref_bgr_full, (self.track_w, self.track_h), interpolation=cv2.INTER_AREA)
        ref_small_gray = cv2.cvtColor(ref_small_bgr, cv2.COLOR_BGR2GRAY)
        self.ref_mask_track = build_watermark_exclusion_mask(ref_small_gray)
        self.ref_gray_track = self.clahe.apply(ref_small_gray)

        self.ref_kp, self.ref_des = self.sift.detectAndCompute(self.ref_gray_track, self.ref_mask_track)
        self.ref_landmark_count = 0 if self.ref_kp is None else len(self.ref_kp)
        print(f"[ANCHOR] Ready ({self.ref_landmark_count} real wall SIFT landmarks; watermarks excluded).")

    def load_anchor(self):
        if os.path.exists(self.json_path) and os.path.exists(self.img_path):
            try:
                with open(self.json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                pts = order_points_clockwise(np.array(data["corners"], dtype=np.float32))
                img = cv2.imread(self.img_path)
                if img is not None and pts.shape == (4, 2):
                    self.ref_frame_raw = img
                    self.ref_corners_raw = pts
                    self.poster_scale_factor = float(data.get("scale", 1.0))
                    self._prepare_reference_for_stream(img.shape[0], img.shape[1])
                    self.has_anchor = True
                    print(f"[INFO] Loaded saved wall position from '{self.anchor_dir}/'")
            except Exception as e:
                print(f"[WARNING] Could not load saved wall anchor: {e}")

    def save_anchor(self, ref_frame, corners):
        os.makedirs(self.anchor_dir, exist_ok=True)
        ordered = order_points_clockwise(corners)
        cv2.imwrite(self.img_path, ref_frame)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump({
                "corners": ordered.tolist(),
                "height": int(ref_frame.shape[0]),
                "width": int(ref_frame.shape[1]),
                "scale": 1.0,
            }, f, indent=2)

        self.poster_scale_factor = 1.0
        self.ref_frame_raw = ref_frame.copy()
        self.ref_corners_raw = ordered.copy()
        self._prepare_reference_for_stream(ref_frame.shape[0], ref_frame.shape[1])
        self.has_anchor = True
        self.pin_points = []
        self.frozen_frame = None

        self._initialize_tracking(self.ref_gray_track, self.ref_mask_track, np.eye(3, dtype=np.float64))
        print(f"[SUCCESS] Wall position saved with {self.ref_landmark_count} real room landmarks!")

    def reset_anchor(self):
        with self._lock:
            self.has_anchor = False
            self.is_tracking = False
            self.H_current = None
            self.prev_gray_track = None
            self.lk_pts = None
            self.pin_points = []
            self.frozen_frame = None
            self._pending_reloc = None
            self.corner_filter.reset()
        print("\n[SELECT POSITION] Click JUST ONCE on the wall where you want the poster!")
        print(" -> Scroll wheel or [+] / [-] adjusts poster size.")
        print(" -> Keep at least 1 landmark (socket, frame, corner, furniture edge) in view.\n")

    def toggle_selection_mode(self):
        if not self.has_anchor:
            self.single_click_mode = not self.single_click_mode
            self.pin_points = []
            self.frozen_frame = None
            mode_str = "1-CLICK SINGLE POSITION" if self.single_click_mode else "4-CORNER CUSTOM QUAD"
            print(f"[MODE] Switched to {mode_str} selection.")

    def toggle_freeze_for_pinning(self):
        if not self.has_anchor:
            if self.frozen_frame is None and self.latest_live_frame is not None:
                self.frozen_frame = self.latest_live_frame.copy()
                self.pin_points = []
            else:
                self.frozen_frame = None
                self.pin_points = []

    # ------------------------------------------------------------------
    # Mouse Callback (1-Click Center Placement + Scroll Resize!)
    # ------------------------------------------------------------------
    def _make_single_click_quad(self, cx, cy, frame_w, frame_h):
        box_w = frame_w * self.box_Scale_ui
        box_h = box_w / max(self.poster_aspect, 0.25)
        return make_box_around_center(cx, cy, box_w, box_h)

    def mouse_callback(self, event, x, y, flags, param):
        self.cursor_pos = (int(x), int(y))

        if event == cv2.EVENT_MOUSEWHEEL:
            # Scroll up = bigger, scroll down = smaller
            self.adjust_poster_size(1.10 if flags > 0 else 0.91)
            return

        if self.has_anchor:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            base_frame = self.frozen_frame if self.frozen_frame is not None else self.latest_live_frame
            if base_frame is None:
                return

            fh, fw = base_frame.shape[:2]
            if self.single_click_mode:
                # 1 SINGLE CLICK -> Instantly create & anchor poster centered at (x, y)!
                quad = self._make_single_click_quad(float(x), float(y), fw, fh)
                self.save_anchor(base_frame.copy(), quad)
            else:
                # Optional 4-corner mode
                if self.frozen_frame is None:
                    self.frozen_frame = base_frame.copy()
                if len(self.pin_points) < 4:
                    self.pin_points.append([float(x), float(y)])
                    if len(self.pin_points) == 4:
                        self.save_anchor(self.frozen_frame.copy(), np.array(self.pin_points, dtype=np.float32))

        elif event == cv2.EVENT_RBUTTONDOWN and not self.single_click_mode:
            if self.pin_points:
                self.pin_points.pop()
                if not self.pin_points:
                    self.frozen_frame = None

    # ------------------------------------------------------------------
    # SIFT Relocalization & Drift-Elimination
    # ------------------------------------------------------------------
    def _match_to_reference(self, gray_track, mask_track):
        """
        Matches live tracking-res frame against saved Reference Wall using SIFT + Adaptive Geometry.
        Returns (H_track, inliers) or (None, 0).
        """
        if self.ref_des is None or self.ref_kp is None or len(self.ref_kp) < 6:
            return None, 0

        kp_live, des_live = self.sift.detectAndCompute(gray_track, mask_track)
        if des_live is None or kp_live is None or len(kp_live) < 6:
            return None, 0

        raw_matches = self.bf.knnMatch(self.ref_des, des_live, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.74 * n.distance:
                    good.append(m)

        if len(good) < 8:
            return None, 0

        pts_ref = np.float32([self.ref_kp[m.queryIdx].pt for m in good])
        pts_live = np.float32([kp_live[m.trainIdx].pt for m in good])

        H_found, _, inliers = estimate_adaptive_transform(
            pts_ref, pts_live,
            self.track_w, self.track_h,
            self._scaled_ref_corners_track(),
            self.ref_area_track * (self.poster_scale_factor ** 2),
        )
        if H_found is None or inliers < 8:
            return None, 0

        return H_found, inliers

    def _launch_bg_relocalizer(self, gray_copy, mask_copy):
        with self._lock:
            if self._bg_busy:
                return
            self._bg_busy = True
            self._H_since_bg = np.eye(3, dtype=np.float64)

        def _worker():
            try:
                H_found, inliers = self._match_to_reference(gray_copy, mask_copy)
                with self._lock:
                    self._pending_reloc = (H_found, inliers)
            finally:
                with self._lock:
                    self._bg_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Watermark-Masked Optical Flow Tracking
    # ------------------------------------------------------------------
    def _detect_lk_features(self, gray_track, mask_track):
        return cv2.goodFeaturesToTrack(
            gray_track,
            maxCorners=320,
            qualityLevel=0.008,
            minDistance=9,
            blockSize=7,
            mask=mask_track,
        )

    def _initialize_tracking(self, gray_track, mask_track, H_init):
        self.H_current = H_init.astype(np.float64)
        self.prev_gray_track = gray_track.copy()
        self.prev_mask_track = mask_track.copy()
        self.lk_pts = self._detect_lk_features(gray_track, mask_track)
        self.is_tracking = True
        self._consecutive_reloc_misses = 0
        self.corner_filter.reset()

    def _drop_tracking(self):
        self.is_tracking = False
        self.H_current = None
        self.prev_gray_track = None
        self.lk_pts = None
        self.last_inliers = 0
        self.corner_filter.reset()

    def _step_optical_flow(self, gray_track, mask_track):
        if self.prev_gray_track is None or self.H_current is None:
            return False

        if self.lk_pts is None or len(self.lk_pts) < 35:
            self.lk_pts = self._detect_lk_features(self.prev_gray_track, self.prev_mask_track)
            if self.lk_pts is None or len(self.lk_pts) < 8:
                return False

        lk_params = dict(
            winSize=(23, 23),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        pts_next, st_f, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray_track, gray_track, self.lk_pts, None, **lk_params)
        if pts_next is None:
            return False
        pts_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray_track, self.prev_gray_track, pts_next, None, **lk_params)
        if pts_back is None:
            return False

        fb_err = np.linalg.norm((self.lk_pts - pts_back).reshape(-1, 2), axis=1)
        valid = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 1.5)

        # Also discard any tracked point that drifted into a watermark exclusion zone
        next_xy = pts_next.reshape(-1, 2)
        in_bounds = (
            (next_xy[:, 0] >= 0) & (next_xy[:, 0] < self.track_w) &
            (next_xy[:, 1] >= 0) & (next_xy[:, 1] < self.track_h)
        )
        valid &= in_bounds
        valid_idx = np.where(valid)[0]
        if len(valid_idx) > 0:
            xi = next_xy[valid_idx, 0].astype(np.int32)
            yi = next_xy[valid_idx, 1].astype(np.int32)
            not_wm = mask_track[yi, xi] > 0
            valid_idx = valid_idx[not_wm]

        if len(valid_idx) < 8:
            return False

        good_prev = self.lk_pts[valid_idx].reshape(-1, 2)
        good_next = pts_next[valid_idx].reshape(-1, 2)

        # Frame-to-frame delta using stable 4-DOF Similarity (or 8-DOF when wide spread)
        M_sim, mask_sim = cv2.estimateAffinePartial2D(
            good_prev, good_next, method=cv2.RANSAC, ransacReprojThreshold=2.5
        )
        if M_sim is None or mask_sim is None or not is_plausible_similarity_matrix(M_sim):
            return False

        inlier_b = mask_sim.ravel() == 1
        if int(np.count_nonzero(inlier_b)) < 7:
            return False

        H_delta = np.vstack([M_sim, [0.0, 0.0, 1.0]]).astype(np.float64)
        if len(good_prev) >= 35:
            sx = float(np.ptp(good_prev[inlier_b, 0])) / float(self.track_w)
            sy = float(np.ptp(good_prev[inlier_b, 1])) / float(self.track_h)
            if sx >= 0.32 and sy >= 0.28:
                H_h, m_h = cv2.findHomography(good_prev, good_next, cv2.USAC_MAGSAC, 2.5)
                if H_h is not None and m_h is not None and int(m_h.sum()) >= 25:
                    H_delta = H_h.astype(np.float64)
                    inlier_b = m_h.ravel() == 1

        H_candidate = H_delta @ self.H_current
        scaled_ref = self._scaled_ref_corners_track()
        proj = cv2.perspectiveTransform(scaled_ref.reshape(-1, 1, 2), H_candidate).reshape(4, 2)
        if not is_valid_projected_quad(
            proj, self.track_w, self.track_h,
            self.ref_area_track * (self.poster_scale_factor ** 2),
            min_overlap=0.06,
        ):
            return False

        self.H_current = H_candidate
        with self._lock:
            if self._bg_busy:
                self._H_since_bg = H_delta @ self._H_since_bg

        kept = good_next[inlier_b].reshape(-1, 1, 2)
        if len(kept) < 90:
            fresh = self._detect_lk_features(gray_track, mask_track)
            if fresh is not None and len(fresh) >= 8:
                kept = fresh
        self.lk_pts = kept
        self.prev_gray_track = gray_track.copy()
        self.prev_mask_track = mask_track.copy()
        return True

    # ------------------------------------------------------------------
    # Main Per-Frame Update
    # ------------------------------------------------------------------
    def update(self, frame, sync_reloc=False):
        """
        Updates tracker with a live BGR frame.
        Returns (tracked_full_res_corners_or_None, frozen_override_or_None).
        """
        self.latest_live_frame = frame
        fh, fw = frame.shape[:2]
        self.frame_idx += 1

        # Selection mode: compute real-time landmark preview dots every 4 frames so user sees what camera sees
        if not self.has_anchor:
            base = self.frozen_frame if self.frozen_frame is not None else frame
            if self.frame_idx % 4 == 1 or not self.live_preview_landmarks:
                tw = self.TRACK_WIDTH
                th = max(180, int(round(fh * (tw / float(fw)))))
                small = cv2.resize(base, (tw, th), interpolation=cv2.INTER_AREA)
                small_g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                m = build_watermark_exclusion_mask(small_g)
                pts = self._detect_lk_features(self.clahe.apply(small_g), m)
                if pts is not None:
                    xy = pts.reshape(-1, 2).copy()
                    xy[:, 0] *= fw / float(tw)
                    xy[:, 1] *= fh / float(th)
                    self.live_preview_landmarks = xy
                else:
                    self.live_preview_landmarks = []
            return None, (self.frozen_frame.copy() if self.frozen_frame is not None else None)

        if self.ref_bgr_full is None or self.ref_bgr_full.shape[:2] != (fh, fw):
            self._prepare_reference_for_stream(fh, fw)

        small_bgr = cv2.resize(frame, (self.track_w, self.track_h), interpolation=cv2.INTER_AREA)
        small_gray_raw = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        mask_track = build_watermark_exclusion_mask(small_gray_raw)
        gray_track = self.clahe.apply(small_gray_raw)

        # 1. Apply completed background SIFT relocalization / drift-correction
        pending = None
        with self._lock:
            if self._pending_reloc is not None:
                pending = self._pending_reloc
                H_catchup = self._H_since_bg.copy()
                self._pending_reloc = None

        if pending is not None:
            H_reloc, inliers = pending
            if H_reloc is not None:
                H_synced = H_catchup @ H_reloc
                scaled_ref = self._scaled_ref_corners_track()
                proj = cv2.perspectiveTransform(scaled_ref.reshape(-1, 1, 2), H_synced).reshape(4, 2)
                if is_valid_projected_quad(
                    proj, self.track_w, self.track_h,
                    self.ref_area_track * (self.poster_scale_factor ** 2),
                    min_overlap=0.08,
                ):
                    self.last_inliers = inliers
                    self._consecutive_reloc_misses = 0
                    if not self.is_tracking:
                        self._initialize_tracking(gray_track, mask_track, H_synced)
                    else:
                        # Drift-free anchor correction
                        self.H_current = H_synced
            else:
                self._consecutive_reloc_misses += 1
                if self.is_tracking and self._consecutive_reloc_misses >= 5:
                    self._drop_tracking()

        # 2. Step 60-FPS LK optical flow
        if self.is_tracking:
            if not self._step_optical_flow(gray_track, mask_track):
                self._drop_tracking()

        # 3. Trigger SIFT reference matching
        if sync_reloc:
            H_s, inl = self._match_to_reference(gray_track, mask_track)
            if H_s is not None:
                self.last_inliers = inl
                self._consecutive_reloc_misses = 0
                if not self.is_tracking:
                    self._initialize_tracking(gray_track, mask_track, H_s)
                else:
                    self.H_current = H_s
            else:
                self._consecutive_reloc_misses += 1
                if self.is_tracking and self._consecutive_reloc_misses >= 5:
                    self._drop_tracking()
        else:
            if (not self.is_tracking) or (self.frame_idx % 6 == 0):
                self._launch_bg_relocalizer(gray_track.copy(), mask_track.copy())

        # 4. Project to full-resolution camera stream & apply One-Euro smoothing
        if self.is_tracking and self.H_current is not None:
            scaled_ref = self._scaled_ref_corners_track()
            corners_t = cv2.perspectiveTransform(
                scaled_ref.reshape(-1, 1, 2), self.H_current
            ).reshape(4, 2)

            if is_valid_projected_quad(
                corners_t, self.track_w, self.track_h,
                self.ref_area_track * (self.poster_scale_factor ** 2),
                min_overlap=0.06,
            ):
                corners_full = corners_t.copy()
                corners_full[:, 0] *= fw / float(self.track_w)
                corners_full[:, 1] *= fh / float(self.track_h)
                return self.corner_filter.filter(corners_full), None
            else:
                self._drop_tracking()

        return None, None

    # ------------------------------------------------------------------
    # Interactive 1-Click Setup UI
    # ------------------------------------------------------------------
    def draw_pinning_ui(self, frame):
        h, w = frame.shape[:2]

        # Draw subtle cyan dots on real room landmarks so user sees what anchors the wall!
        for pt in self.live_preview_landmarks:
            cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (255, 220, 0), -1)

        if self.single_click_mode:
            cx, cy = self.cursor_pos if self.cursor_pos is not None else (w // 2, h // 2)
            quad = self._make_single_click_quad(float(cx), float(cy), w, h)
            q_i = np.round(quad).astype(np.int32)

            # Translucent preview box under cursor
            preview = frame.copy()
            cv2.fillConvexPoly(preview, q_i, (0, 200, 80))
            cv2.addWeighted(preview, 0.22, frame, 0.78, 0, frame)
            cv2.polylines(frame, [q_i], True, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.drawMarker(frame, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
        else:
            pts = self.pin_points
            for i, pt in enumerate(pts):
                p_i = (int(pt[0]), int(pt[1]))
                cv2.circle(frame, p_i, 7, (0, 255, 0), -1)
                cv2.putText(frame, f"P{i+1}", (p_i[0] + 10, p_i[1] - 8),
                            cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 0), 2)
                if i > 0:
                    cv2.line(frame, (int(pts[i - 1][0]), int(pts[i - 1][1])), p_i, (0, 255, 255), 2)

        # Landmark strength indicator + instructions banner
        lm_count = len(self.live_preview_landmarks)
        if lm_count >= 50:
            lm_msg, lm_col = f"WALL LANDMARKS: STRONG ({lm_count} pts)", (0, 255, 0)
        elif lm_count >= 18:
            lm_msg, lm_col = f"WALL LANDMARKS: OK ({lm_count} pts)", (0, 215, 255)
        else:
            lm_msg, lm_col = f"WALL LANDMARKS: LOW ({lm_count}) - Include a switch/edge/corner in view!", (0, 110, 255)

        overlay = frame.copy()
        cv2.rectangle(overlay, (10, h - 72), (w - 10, h - 10), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
        cv2.rectangle(frame, (10, h - 72), (w - 10, h - 10), lm_col, 2)

        if self.single_click_mode:
            line1 = "1-CLICK MODE: Click ONCE on the wall where you want the poster!"
        else:
            line1 = f"4-CORNER MODE: Click 4 corners ({len(self.pin_points)}/4) | Press [4] for 1-Click Mode"
        line2 = f"{lm_msg} | Scroll or [+/-]: Poster Size | [4]: Mode"

        cv2.putText(frame, line1, (22, h - 45), cv2.FONT_HERSHEY_DUPLEX, 0.54, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, line2, (22, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.47, lm_col, 1, cv2.LINE_AA)
