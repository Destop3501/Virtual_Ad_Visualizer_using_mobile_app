import cv2
import numpy as np

class HomographyWarper:
    def __init__(self, poster_image_path="assets/sample_poster.png", alpha=1.0):
        """
        Loads poster and handles perspective warping & blending onto detected surfaces.
        """
        self.poster = cv2.imread(poster_image_path)
        if self.poster is None:
            raise FileNotFoundError(f"Could not load poster image from {poster_image_path}")
        
        self.alpha = alpha
        self.ph, self.pw = self.poster.shape[:2]
        self.src_pts = np.array([
            [0, 0],
            [self.pw - 1, 0],
            [self.pw - 1, self.ph - 1],
            [0, self.ph - 1]
        ], dtype="float32")

    def set_poster(self, new_poster_path):
        """Allows swapping the poster image dynamically."""
        new_img = cv2.imread(new_poster_path)
        if new_img is not None:
            self.poster = new_img
            self.ph, self.pw = self.poster.shape[:2]
            self.src_pts = np.array([
                [0, 0],
                [self.pw - 1, 0],
                [self.pw - 1, self.ph - 1],
                [0, self.ph - 1]
            ], dtype="float32")
            return True
        return False

    def overlay_poster(self, frame, dst_corners):
        """
        Warps the poster onto dst_corners (4 points: TL, TR, BR, BL) and seamlessly blends it into the frame.
        """
        fh, fw = frame.shape[:2]
        dst_pts = np.array(dst_corners, dtype="float32")

        # Compute Homography matrix
        H, _ = cv2.findHomography(self.src_pts, dst_pts)
        if H is None:
            return frame

        # Warp poster to camera frame dimensions
        warped_poster = cv2.warpPerspective(self.poster, H, (fw, fh))

        # Create mask for the warped poster
        mask = np.zeros((fh, fw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)

        # Anti-alias mask edges slightly
        mask_3ch = cv2.merge([mask, mask, mask]) / 255.0

        # Combine background and warped poster
        if self.alpha >= 0.99:
            inv_mask_3ch = 1.0 - mask_3ch
            result = (frame * inv_mask_3ch + warped_poster * mask_3ch).astype(np.uint8)
        else:
            # Semi-transparent blending
            inv_mask_3ch = 1.0 - (mask_3ch * self.alpha)
            result = (frame * inv_mask_3ch + warped_poster * (mask_3ch * self.alpha)).astype(np.uint8)

        # Draw a thin stylish frame border around the poster
        cv2.polylines(result, [dst_pts.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)

        return result
