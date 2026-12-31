import cv2
from ultralytics import YOLO

# Load the trained model
model = YOLO(r"C:\Users\dell\Downloads\runs\runs\train\weights\best.pt")

# Video paths
input_video_path = r"C:\Users\dell\Downloads\20659774-hd_1920_1080_24fps.mp4"
output_video_path = "out.mp4"

# Open video
video_capture = cv2.VideoCapture(input_video_path)

if not video_capture.isOpened():
  raise RuntimeError("Could not open input video")

# Get video properties
frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = video_capture.get(cv2.CAP_PROP_FPS)
total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

# Create video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out_video = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

if not out_video.isOpened():
  video_capture.release()
  raise RuntimeError("Could not create output video")

# Process video
frame_count = 0
while video_capture.isOpened():
  ret, frame = video_capture.read()
  if not ret:
    break

  # Detect ducks
  results = model(frame, conf=0.5, verbose=False)[0]

  # Draw bounding boxes
  for result in results.boxes.data.tolist():
    x1, y1, x2, y2, conf, cls = result[:6]
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    cls = int(cls)
    label = f"{model.names[cls]} {conf:.2f}"

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
    cv2.putText(frame, label, (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

  # Save processed frame
  out_video.write(frame)

  # Print progress
  frame_count += 1
  print(f"Processed frame {frame_count}/{total_frames}")

# Release resources
video_capture.release()
out_video.release()

print(f"Output video saved to {output_video_path}")