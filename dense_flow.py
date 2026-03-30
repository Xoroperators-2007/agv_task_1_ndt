import cv2
import numpy as np

print("Initializing Dense Optical Flow (Farneback)...")

video_path = 'OPTICAL_FLOW.mp4'
cap = cv2.VideoCapture(video_path)

# --- VIDEO WRITER SETUP ---
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
if fps == 0: fps = 30

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('dense_output.mp4', fourcc, fps, (width, height))

# Read the first frame and convert to grayscale
ret, frame1 = cap.read()
if not ret:
    print("Error: Could not read video.")
    exit()

prvs = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

# Create a blank HSV (Hue, Saturation, Value) canvas to colorize the motion
hsv = np.zeros_like(frame1)
hsv[..., 1] = 255 # Crank the saturation to maximum so colors pop

print("Processing video and saving to dense_output.mp4...")
print("Dense flow requires heavy math, so this might take a minute...")
frame_count = 0

# --- THE DENSE TRACKING LOOP ---
while True:
    ret, frame2 = cap.read()
    if not ret:
        break

    next_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # 1. Calculate Dense Optical Flow (The heavy lifting)
    flow = cv2.calcOpticalFlowFarneback(prvs, next_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    # 2. Convert the raw flow vectors (X/Y movement) into Speed and Direction
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    # 3. Map Direction to Color (Hue)
    hsv[..., 0] = ang * 180 / np.pi / 2
    
    # 4. Map Speed to Brightness (Value)
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

    # Convert the crazy HSV colors back to standard BGR so we can save the video
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Save the frame to our output video
    out.write(bgr)

    # Update the previous frame for the next loop
    prvs = next_gray

    frame_count += 1
    if frame_count % 50 == 0:
        print(f"Processed {frame_count} frames...")

cap.release()
out.release()
print("\nBonus Complete! Saved 'dense_output.mp4'.")