import threading
import time
import cv2
import dxcam
import numpy as np
from ultralytics import YOLO
import win32api
import win32con
import win32gui
import win32ui

# Load YOLO model (CPU mode)
model = YOLO('yolov8n.pt')  # Nano model for speed; replace with custom model if trained
model.to('cpu')  # Explicitly set to CPU

# Screen capture settings (optimized for CPU)
camera = dxcam.create(output_idx=0, output_color="BGR")  # Primary monitor
region = (0, 0, 1280, 720)  # Lower res for CPU (adjust to your game window)
frame_rate = 15  # Lower FPS to reduce CPU load (tweak as needed)

# Global variables for overlay
overlay_window = None
frame_with_boxes = None
lock = threading.Lock()
running = True

def create_overlay_window():
    """Create a transparent topmost window for overlay."""
    global overlay_window
    hwnd = win32gui.CreateWindowEx(
        win32con.WS_EX_TOPMOST | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_TOOLWINDOW,
        win32gui.RegisterClass((win32gui.WNDCLASS(),)),
        "Overlay",
        win32con.WS_POPUP,
        0, 0, region[2], region[3],
        0, 0, win32api.GetModuleHandle(None), None
    )
    win32gui.SetLayeredWindowAttributes(hwnd, 0, 255, win32con.LWA_ALPHA)
    win32gui.ShowWindow(hwnd, win32con.SW_SHOW)
    overlay_window = hwnd
    return hwnd

def draw_on_overlay(hwnd, frame):
    """Draw the frame with boxes on the overlay window."""
    hdc = win32gui.GetDC(hwnd)
    w = frame.shape[1]
    h = frame.shape[0]
    mfc_dc = win32ui.CreateDCFromHandle(hdc)
    save_dc = mfc_dc.CreateCompatibleDC()
    save_bitmap = win32ui.CreateBitmap()
    save_bitmap.CreateCompatibleBitmap(mfc_dc, w, h)
    save_dc.SelectObject(save_bitmap)
    save_dc.DrawBitmap((0, 0), (w, h), cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA))
    mfc_dc.BitBlt((0, 0), (w, h), save_dc, (0, 0), win32con.SRCCOPY)
    save_bitmap.DeleteObject()
    save_dc.DeleteDC()
    mfc_dc.DeleteDC()
    win32gui.ReleaseDC(hwnd, hdc)

def capture_and_detect():
    """Background thread: Capture frames and run detection."""
    global frame_with_boxes, running
    while running:
        start_time = time.time()
        frame = camera.grab(region)
        if frame is None:
            continue
        
        # Resize frame for faster CPU processing
        frame = cv2.resize(frame, (640, 360))  # Half resolution for YOLO
        
        # Run object detection
        results = model(frame, conf=0.4)  # Lower confidence for CPU
        
        # Draw bounding boxes (filter for 'enemy' class; adapt class ID)
        annotated_frame = frame.copy()
        for result in results:
            for box in result.boxes:
                if result.names[int(box.cls)] == 'person':  # Change to 'enemy' for custom model
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red box
        
        # Resize back to original for overlay
        annotated_frame = cv2.resize(annotated_frame, (region[2], region[3]))
        
        with lock:
            frame_with_boxes = annotated_frame
        
        # Throttle to target FPS
        time.sleep(max(0, 1/frame_rate - (time.time() - start_time)))

def overlay_loop(hwnd):
    """Background thread: Update overlay with latest frame."""
    global frame_with_boxes, running
    while running:
        with lock:
            if frame_with_boxes is not None:
                draw_on_overlay(hwnd, frame_with_boxes)
        time.sleep(0.01)  # Low latency update

if __name__ == "__main__":
    hwnd = create_overlay_window()
    
    # Start capture/detect thread
    capture_thread = threading.Thread(target=capture_and_detect)
    capture_thread.start()
    
    # Start overlay thread
    overlay_thread = threading.Thread(target=overlay_loop, args=(hwnd,))
    overlay_thread.start()
    
    # Main loop: Wait for quit
    while running:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False
            break
    
    # Cleanup
    capture_thread.join()
    overlay_thread.join()
    camera.stop()
    win32gui.DestroyWindow(hwnd)
    cv2.destroyAllWindows()