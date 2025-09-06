import subprocess
import sys
import os

def train_yolo():
    # Define training parameters
    model = "yolov8n.pt"  # Nano model for CPU speed
    data_yaml = os.path.join("dataset", "data.yaml")
    epochs = 50
    imgsz = 640
    batch = 4
    device = "cpu"

    # Check if data.yaml exists
    if not os.path.exists(data_yaml):
        print(f"Error: {data_yaml} not found. Please create it in the dataset folder.")
        sys.exit(1)

    # Construct the YOLO training command
    command = [
        "yolo",
        "task=detect",
        "mode=train",
        f"model={model}",
        f"data={data_yaml}",
        f"epochs={epochs}",
        f"imgsz={imgsz}",
        f"batch={batch}",
        f"device={device}"
    ]

    # Join command into a single string
    cmd_str = " ".join(command)
    print(f"Running training command: {cmd_str}")

    # Execute the command
    try:
        result = subprocess.run(cmd_str, shell=True, check=True, text=True, capture_output=True)
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Training failed: {e.stderr}")
        sys.exit(1)

if __name__ == "__main__":
    train_yolo()