import cv2
import numpy as np

def get_optical_flow(prev_frame, curr_frame, prev_points, window_size=15):
    """
    Computes sparse optical flow using the Lucas-Kanade method from scratch.
    
    Args:
        prev_frame: The previous video frame (grayscale).
        curr_frame: The current video frame (grayscale).
        prev_points: A numpy array of (x, y) coordinates to track.
        window_size: The size of the pixel neighborhood to analyze.
        
    Returns:
        new_points: The calculated new positions of the points.
        status: An array of 1s and 0s indicating if the tracking was successful.
    """
    # Convert frames to float32 for precise mathematical calculations
    prev_frame = prev_frame.astype(np.float32)
    curr_frame = curr_frame.astype(np.float32)

    # 1. Calculate image gradients (Spatial derivatives)
    # How much does the pixel intensity change when moving left/right (Ix) or up/down (Iy)?
    Ix = cv2.Sobel(prev_frame, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(prev_frame, cv2.CV_32F, 0, 1, ksize=3)

    # 2. Calculate the temporal gradient (Time derivative)
    # How much did the pixel intensity change between the old frame and the new frame?
    It = curr_frame - prev_frame

    half_w = window_size // 2
    
    new_points = []
    status = []

    # Loop through every point we want to track
    for pt in prev_points:
        # Extract the exact x, y coordinates
        x, y = pt.ravel()
        px, py = int(round(x)), int(round(y))

        # Check if the window around our point goes off the edge of the screen
        if (px - half_w >= 0 and px + half_w + 1 < prev_frame.shape[1] and
            py - half_w >= 0 and py + half_w + 1 < prev_frame.shape[0]):
            
            # 3. Extract the small window around our point for Ix, Iy, and It
            Ix_window = Ix[py - half_w : py + half_w + 1, px - half_w : px + half_w + 1].flatten()
            Iy_window = Iy[py - half_w : py + half_w + 1, px - half_w : px + half_w + 1].flatten()
            It_window = It[py - half_w : py + half_w + 1, px - half_w : px + half_w + 1].flatten()

            # 4. The Lucas-Kanade Math Matrix
            # We set up the equation: A * v = b
            A = np.vstack((Ix_window, Iy_window)).T
            b = -It_window.reshape(-1, 1)

            # Use NumPy's Least Squares solver to find 'v' (the velocity/movement vector)
            nu, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            
            # nu[0] is the movement in the x direction (u)
            # nu[1] is the movement in the y direction (v)
            u = nu[0][0]
            v = nu[1][0]

            # Add the calculated movement to the old point to get the new point location
            new_points.append([[x + u, y + v]])
            status.append(1) # Status 1 means success!
        else:
            # The point moved too close to the edge of the screen, tracking failed
            new_points.append([[x, y]])
            status.append(0) # Status 0 means failure

    # Format the outputs to match OpenCV's standard output structures
    return np.array(new_points, dtype=np.float32), np.array(status, dtype=np.uint8).reshape(-1, 1)