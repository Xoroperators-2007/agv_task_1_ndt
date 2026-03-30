import cv2
import numpy as np

print("Initializing Lucas-Kanade Optical Flow...")

video_path = 'OPTICAL_FLOW.mp4' 
cap = cv2.VideoCapture(video_path)

# --- VIDEO WRITER SETUP ---
# Grab the width, height, and FPS of the original video
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
if fps == 0: fps = 30 # Fallback just in case

# Create the video writer to save our output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_flow.mp4', fourcc, fps, (width, height))

# Parameters for ShiTomasi corner detection
feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)

# Parameters for Lucas-Kanade optical flow
lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

# Random colors to draw the tracking trails
color = np.random.randint(0, 255, (100, 3))

# Read the first frame
ret, old_frame = cap.read()
if not ret:
    print("Error: Could not read the video file.")
    exit()

old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
mask = np.zeros_like(old_frame)

print("Processing video and saving to output_flow.mp4...")

# --- THE TRACKING LOOP ---
frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break # Video is over
        
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Calculate optical flow
    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

    # Select good points
    if p1 is not None:
        good_new = p1[st == 1]
        good_old = p0[st == 1]

    # Draw the tracks
    for i, (new, old) in enumerate(zip(good_new, good_old)):
        a, b = new.ravel()
        c, d = old.ravel()
        mask = cv2.line(mask, (int(a), int(b)), (int(c), int(d)), color[i].tolist(), 2)
        frame = cv2.circle(frame, (int(a), int(b)), 5, color[i].tolist(), -1)
        
    # Overlay lines and SAVE to the new video file
    img = cv2.add(frame, mask)
    out.write(img)

    # Update previous frame/points
    old_gray = frame_gray.copy()
    p0 = good_new.reshape(-1, 1, 2)
    
    # Print progress so we know it's working
    frame_count += 1
    if frame_count % 50 == 0:
        print(f"Processed {frame_count} frames...")

out.release()
cap.release()
print("Process finished! Check your folder for output_flow.mp4")
