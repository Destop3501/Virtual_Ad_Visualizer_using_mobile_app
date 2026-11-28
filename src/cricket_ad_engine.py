import cv2
import numpy as np
import time
import os

class CricketAdEngine:
    def __init__(self, ad_folder="assets", rotation_interval=8.0, poster_scale=0.5):
        """
        Broadcast-grade Virtual Ad Engine (Cricket match pitch & wall projection style).
        Based on Raptor Architecture:
        - Perspective Homography Transfer (Section 3)
        - CIELAB / HSV Lighting & Shadow Blend (Section 4)
        - Adaptive Chroma-Key Foreground / Player Occlusion (Section 5)
        - Dynamic Sponsor Rotation (Section 7)
        """
        self.poster_scale = poster_scale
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

    def get_centered_quad(self, wall_corners, scale=0.5):
        """
        Calculates perspective-correct inner quadrilateral in the middle of the wall.
        """
        src_unit = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0]
        ], dtype=np.float32)

        H_unit_to_wall = cv2.getPerspectiveTransform(src_unit, wall_corners.astype(np.float32))
        margin = (1.0 - scale) / 2.0
        inner_unit = np.array([
            [margin, margin],
            [1.0 - margin, margin],
            [1.0 - margin, 1.0 - margin],
            [margin, 1.0 - margin]
        ], dtype=np.float32).reshape(-1, 1, 2)

        return cv2.perspectiveTransform(inner_unit, H_unit_to_wall).reshape(4, 2)

    def draw_wall_green_bounds(self, frame, wall_corners):
        """Draws the green highlight for the detected wall space."""
        wall_pts = wall_corners.astype(np.int32)
        
        # Semi-transparent green tint
        overlay = frame.copy()
        cv2.fillConvexPoly(overlay, wall_pts, (0, 220, 0))
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

        # Crisp green bounding polyline
        cv2.polylines(frame, [wall_pts], isClosed=True, color=(0, 255, 0), thickness=2)

    def render_cricket_ad(self, frame, wall_corners):
        """
        Renders the virtual ad on the wall using broadcast cricket techniques:
        1. Perspective Homography
        2. Player / Object Occlusion (keeping hands/people in front of the ad)
        3. Real-world lighting & shadow matching
        """
        fh, fw = frame.shape[:2]
        
        # 1. Highlight wall in green
        self.draw_wall_green_bounds(frame, wall_corners)

        # 2. Get active ad image
        ad_name, ad_img = self.get_current_ad()
        ah, aw = ad_img.shape[:2]

        # 3. Compute 50% centered quad
        dst_corners = self.get_centered_quad(wall_corners, scale=self.poster_scale).astype(np.float32)
        src_pts = np.array([[0, 0], [aw - 1, 0], [aw - 1, ah - 1], [0, ah - 1]], dtype=np.float32)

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
            # Extract luminance of real wall in Lab space
            frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            ad_lab = cv2.cvtColor(warped_ad, cv2.COLOR_BGR2LAB)
            
            # Wall luminance L channel normalized
            wall_l = frame_lab[:, :, 0].astype(np.float32) / 255.0
            # Modulate ad brightness based on real wall lighting & shadows
            ad_lab[:, :, 0] = np.clip(ad_lab[:, :, 0] * (0.4 + 0.6 * wall_l), 0, 255).astype(np.uint8)
            warped_ad = cv2.cvtColor(ad_lab, cv2.COLOR_LAB2BGR)

        # 5. Player / Person Occlusion Masking (Section 5 of Raptor doc)
        final_mask = ad_mask.copy()

        if self.occlusion_enabled:
            # Sample reference wall color around the perimeter of the ad
            wall_sample_mask = np.zeros((fh, fw), dtype=np.uint8)
            cv2.fillConvexPoly(wall_sample_mask, wall_corners.astype(np.int32), 255)
            # Area inside wall but outside the ad
            wall_bg_only = cv2.bitwise_and(wall_sample_mask, cv2.bitwise_not(ad_mask))

            wall_pixels = frame[wall_bg_only > 0]
            if len(wall_pixels) > 100:
                # Median wall color in HSV space
                wall_hsv_pixels = cv2.cvtColor(wall_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
                med_hsv = np.median(wall_hsv_pixels, axis=0)

                # Convert entire frame to HSV to detect what is wall vs what is person/foreground
                frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                diff = np.abs(frame_hsv.astype(np.float32) - med_hsv.astype(np.float32))
                # Hue circular distance
                diff[:, :, 0] = np.minimum(diff[:, :, 0], 180 - diff[:, :, 0])
                color_dist = np.sqrt(np.sum(diff ** 2, axis=2))

                # Pixels that deviate significantly from the wall are foreground (player/hand)
                foreground_mask = (color_dist > 45).astype(np.uint8) * 255
                foreground_inside_ad = cv2.bitwise_and(foreground_mask, ad_mask)
                
                # Clean noise using morphological closing
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                foreground_inside_ad = cv2.morphologyEx(foreground_inside_ad, cv2.MORPH_CLOSE, k)

                # Keep foreground objects in front of the ad!
                final_mask = cv2.bitwise_and(ad_mask, cv2.bitwise_not(foreground_inside_ad))

        # 6. Composite the ad onto the camera frame
        mask_3ch = cv2.merge([final_mask, final_mask, final_mask]) / 255.0
        inv_mask_3ch = 1.0 - mask_3ch
        result = (frame * inv_mask_3ch + warped_ad * mask_3ch).astype(np.uint8)

        # Draw frame border around the ad
        cv2.polylines(result, [dst_corners.astype(np.int32)], isClosed=True, color=(255, 255, 255), thickness=2)

        return result
