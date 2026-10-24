from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/aerospace_tracking/visdrone_weather_hardened/weights/best.pt")
video_path = "/Users/rithwik/YTcutter/Heavy Rain and Mist Over City Street at Night - Duskbound (720p).mp4"
capture = cv2.VideoCapture(video_path)

width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = capture.get(cv2.CAP_PROP_FPS) or 30.0  # keep the exact rate (e.g. 29.97); fall back to 30 if the file reports 0
print(f"The drone video is running at: {fps:.2f} FPS")
OUTPUT_PATH = "hud_tracking_output3.mp4"
out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

print("Initiating Flight Tracking HUD...")

while capture.isOpened():
    success, frame = capture.read()
    if not success:
        break

    results = model.track(frame, persist=True, tracker="botsort.yaml", conf=0.30, verbose=False, device="mps")
    annotated_frame = results[0].plot()

    if results[0].boxes is not None and results[0].boxes.id is not None:
        active_ids = results[0].boxes.id.int().cpu().tolist()
        print(f"Live Tracking | {len(active_ids)} locked targets | IDs: {active_ids}")

    out.write(annotated_frame)
    cv2.imshow("M3 Pro Tracking HUD", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

capture.release()
out.release()
cv2.destroyAllWindows()
print(f"Tracking complete. Output saved as {OUTPUT_PATH}")
