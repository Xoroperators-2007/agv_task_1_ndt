import pybullet as p
import cv2
import numpy as np
import time

import lk                  # Your Optical Flow math engine
import simulation_setup    # The task's provided environment script

def get_agent_camera_frame(car_id):
    pos, orn = p.getBasePositionAndOrientation(car_id)
    rot_mat = p.getMatrixFromQuaternion(orn)
    
    forward = np.array([rot_mat[0], rot_mat[3], rot_mat[6]])
    up = np.array([rot_mat[2], rot_mat[5], rot_mat[8]])
    
    eye_pos = np.array(pos) + np.array([0, 0, 0.4]) + forward * 0.2
    target_pos = eye_pos + forward * 5.0
    
    view_matrix = p.computeViewMatrix(cameraEyePosition=eye_pos, cameraTargetPosition=target_pos, cameraUpVector=up)
    proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=float(640)/480, nearVal=0.1, farVal=100.0)
    
    _, _, rgbImg, _, _ = p.getCameraImage(640, 480, viewMatrix=view_matrix, projectionMatrix=proj_matrix)
    
    rgb_array = np.reshape(rgbImg, (480, 640, 4))[:, :, :3]
    rgb_array = np.ascontiguousarray(rgb_array, dtype=np.uint8)
    gray_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    
    return rgb_array, gray_array

def calculate_foe(good_old, good_new):
    A, b = [], []
    for old_pt, new_pt in zip(good_old, good_new):
        x1, y1 = old_pt.ravel()
        x2, y2 = new_pt.ravel()
        u, v = x2 - x1, y2 - y1
        if abs(u) > 0.5 or abs(v) > 0.5: 
            A.append([-v, u])
            b.append([u * y1 - v * x1])
    if len(A) >= 2:
        try:
            foe, _, _, _ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
            return int(foe[0][0]), int(foe[1][0])
        except:
            pass
    return 320, 240 

def visual_potential_field(foe_x, foe_y, good_old, good_new, target_x=320):
    k_att = 0.002
    steer_cmd = k_att * (target_x - foe_x)
    k_rep = 50.0
    
    for old_pt, new_pt in zip(good_old, good_new):
        x1, y1 = old_pt.ravel()
        x2, y2 = new_pt.ravel()
        flow_mag = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        
        if flow_mag > 2.0: 
            dist_to_foe = np.sqrt((x1 - foe_x)**2 + (y1 - foe_y)**2)
            if dist_to_foe > 1.0:
                steer_cmd -= k_rep * ((x2 - x1) / (dist_to_foe ** 2))
                
    return np.clip(steer_cmd, -0.4, 0.4)

def main():
    print("Initializing AGV Environment...")
    car_id, steering_joints, motor_joints = simulation_setup.setup_simulation(gui=True)
    
    rgb_frame, prev_gray = get_agent_camera_frame(car_id)
    prev_points = cv2.goodFeaturesToTrack(prev_gray, maxCorners=150, qualityLevel=0.3, minDistance=7)
    
    mask = np.zeros_like(rgb_frame)
    frame_count = 0
    target_speed = 10.0 

    print("========================================")
    print("Simulation Loop Started! Press CTRL+C to quit.")
    print("Ignore any QFontDatabase warnings below.")
    print("========================================")

    try:
        while True:
            # Drive forward
            for j in motor_joints:
                p.setJointMotorControl2(car_id, j, p.VELOCITY_CONTROL, targetVelocity=target_speed, force=1000)
            p.stepSimulation()
            
            curr_rgb, curr_gray = get_agent_camera_frame(car_id)
            
            if prev_points is not None and len(prev_points) > 10:
                new_points, status = lk.get_optical_flow(prev_gray, curr_gray, prev_points)
                good_new = new_points[status.flatten() == 1]
                good_old = prev_points[status.flatten() == 1]
                
                # Brain Logic
                foe_x, foe_y = calculate_foe(good_old, good_new)
                steer_angle = visual_potential_field(foe_x, foe_y, good_old, good_new)
                
                # Steer
                for j in steering_joints:
                    p.setJointMotorControl2(car_id, j, p.POSITION_CONTROL, targetPosition=steer_angle)

                # Visuals
                for new_pt, old_pt in zip(good_new, good_old):
                    a, b = new_pt.ravel()
                    c, d = old_pt.ravel()
                    a, b, c, d = int(a), int(b), int(c), int(d)
                    mask = cv2.line(mask, (a, b), (c, d), (0, 255, 0), 2)
                    curr_rgb = cv2.circle(curr_rgb, (a, b), 3, (0, 0, 255), -1)
                
                curr_rgb = cv2.circle(curr_rgb, (foe_x, foe_y), 10, (255, 0, 0), -1) 
                
                img = cv2.add(curr_rgb, mask)
                cv2.imshow("Agent Optical Flow", img)
                cv2.waitKey(1)
                
                prev_points = good_new.reshape(-1, 1, 2)
                
                # --- HEARTBEAT PRINT ---
                if frame_count % 10 == 0:
                    print(f"Frame {frame_count}: Steer Angle = {steer_angle:.3f} | Tracking {len(good_new)} objects")

            else:
                prev_points = cv2.goodFeaturesToTrack(curr_gray, maxCorners=150, qualityLevel=0.3, minDistance=7)
                mask = np.zeros_like(curr_rgb)

            if frame_count % 15 == 0:
                prev_points = cv2.goodFeaturesToTrack(curr_gray, maxCorners=150, qualityLevel=0.3, minDistance=7)
                mask = np.zeros_like(curr_rgb)

            prev_gray = curr_gray
            frame_count += 1
            time.sleep(1./60.)
            
    except KeyboardInterrupt:
        print("Simulation Ended.")
        p.disconnect()

if __name__ == '__main__':
    main()