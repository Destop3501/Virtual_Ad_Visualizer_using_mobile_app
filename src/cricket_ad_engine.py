import cv2
import numpy as np
import time
import os

class CricketAdEngine:
    def __init__(self, ad_folder="assets", rotation_interval=8.0):
        """
        Broadcast-grade Virtual Ad Engine (Cricket Match Style).
        Fills the pinned wall square completely with the virtual ad.
        Features:
        - Full-square Perspective Homography
        - Player / Person Occlusion (hands and people stay in front of the ad)
        - CIELAB Real-world Lighting & Shadow Matching
        - Dynamic Rotating Sponsor Playlist
        """
        self.rotation_interval = rotation_interval
        self.last_rotation_time = time.time()
        self.ad_index = 0
        self.occlusion_enabled = True
        self.lighting_match_enabled = True

        # Load rotating ad playlist
        self.ads = []
        if os.path.exists(ad_folder):
            valid_exts = (".png", ".jpg", ".jpeg")
            files = sorted([f for f in os.listdir(ad_folder) if f.lower().endswith(valid_exts)])
            for f in files:
                img_path = os.path.join(ad_folder, f)
                img = cv2.imread(img_path)
                if img is not None:
                    self.ads.append((f, img))

        if not self.ads:
            # Fallback default blank banner
            fallback = np.zeros((400, 600, 3), dtype=np.uint8)
            cv2.putText(fallback, "CRICKET AD", (50, 200), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 0), 2)
            self.ads.append(("default.png", fallback))

    def get_current_ad(self):
        """Returns the currently active sponsor ad and rotates on schedule."""
        if time.time() - self.last_rotation_time > self.rotation_interval:
            self.ad_index = (self.ad_index + 1) % len(self.ads)
            self.last_rotation_time = time.time()
        return self.ads[self.ad_index]

    def next_ad(self):
        """Manually skips to the next ad in the playlist."""
        self.ad_index = (self.ad_index + 1) % len(self.ads)
        self.last_rotation_time = time.time()

    def render_cricket_ad(self, frame, pinned_corners):
        """
        Renders the virtual ad so it FULLY fills the pinned square on the wall.
        Preserves player occlusion and ambient lighting.
        """
        fh, fw = frame.shape[:2]
        dst_corners = np.array(pinned_corners, dtype=np.float32)

        # 1. Get active ad image
        ad_name, ad_img = self.get_current_ad()
        ah, aw = ad_img.shape[:2]

        # 2. Source corners of the full poster
        src_pts = np.array([
            [0, 0],
            [aw - 1, 0],
            [aw - 1, ah - 1],
            [0, ah - 1]
        ], dtype=np.float32)

        # 3. Compute 3x3 Homography Matrix to fill the pinned square completely
        H, _ = cv2.findHomography(src_pts, dst_corners)
        if H is None:
            return frame

        # Warp ad image into camera frame
        warped_ad = cv2.warpPerspective(ad_img, H, (fw, fh))

        # Ad boundary mask
        ad_mask = np.zeros((fh, fw), dtype=np.uint8)
        cv2.fillConvexPoly(ad_mask, dst_corners.astype(np.int32), 255)

        # 4. Realistic Lighting & Shadow Matching (Section 4 of Raptor doc)
        if self.lighting_match_enabled:
            frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            ad_lab = cv2.cvtColor(warped_ad, cv2.COLOR_BGR2LAB)

            # Sample real-world luminance L channel
            wall_l = frame_lab[:, :, 0].astype(np.float32) / 255.0
            # Blend real-world shadows over the virtual ad
            ad_lab[:, :, 0] = np.clip(ad_lab[:, :, 0] * (0.35 + 0.65 * wall_l), 0, 255).astype(np.uint8)
            warped_ad = cv2.cvtColor(ad_lab, cv2.COLOR_LAB2BGR)

        # 5. Player / Person Occlusion Masking (Section 5 of Raptor doc)
        final_mask = ad_mask.copy()

        if self.occlusion_enabled:
            # Sample reference wall color around the perimeter of the pinned square
            dilated_mask = cv2.dilate(ad_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
            surrounding_wall = cv2.bitwise_and(dilated_mask, cv2.bitwise_not(ad_mask))

            wall_pixels = frame[surrounding_wall > 0]
            if len(wall_pixels) > 50:
                # Estimate dominant wall color in HSV space
                wall_hsv_pixels = cv2.cvtColor(wall_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
                med_hsv = np.median(wall_hsv_pixels, axis=0)

                # Find any foreground objects (hands, people, clothes) that deviate from wall color
                frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                diff = np.abs(frame_hsv.astype(np.float32) - med_hsv.astype(np.float32))
                diff[:, :, 0] = np.minimum(diff[:, :, 0], 180 - diff[:, :, 0])
                color_dist = np.sqrt(np.sum(diff ** 2, axis=2))

                # Pixels differing from the wall are foreground
                foreground_mask = (color_dist > 40).astype(np.uint8) * 255
                foreground_inside_ad = cv2.bitwise_and(foreground_mask, ad_mask)

                # Clean noise using morphological closing
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                foreground_inside_ad = cv2.morphologyEx(foreground_inside_ad, cv2.MORPH_CLOSE, k)

                # Exclude foreground objects so person stays in front of the ad
                final_mask = cv2.bitwise_and(ad_mask, cv2.bitwise_not(foreground_inside_ad))

        # 6. Composite the ad onto the camera frame
        mask_3ch = cv2.merge([final_mask, final_mask, final_mask]) / 255.0
        inv_mask_3ch = 1.0 - mask_3ch
        result = (frame * inv_mask_3ch + warped_ad * mask_3ch).astype(np.uint8)

        # 7. Draw a clean border and corner pins around the pinned ad
        corner_pts = dst_corners.astype(np.int32)
        cv2.polylines(result, [corner_pts], isClosed=True, color=(0, 255, 0), thickness=2)
        for pt in corner_pts:
            cv2.circle(result, tuple(pt), 4, (0, 255, 0), -1)

        return result
