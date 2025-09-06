import dxcam
import cv2
import os
camera = dxcam.create(output_idx=0, output_color="BGR")
region = (0, 0, 1280, 720)  # Adjust to CS2 resolution
save_dir = "../cs2_training_images"  # Save to root
os.makedirs(save_dir, exist_ok=True)
count = 0
max_images = 1000
while count < max_images:
    frame = camera.grab(region)
    if frame is not None:
        cv2.imwrite(f"{save_dir}/cs2_{count}.jpg", frame)
        count += 1
        print(f"Captured {count}/{max_images}")
    cv2.waitKey(100)
camera.stop()