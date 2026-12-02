
import cv2
from ultralytics import YOLO

# Load the YOLO model
model = YOLO("yolo11n.pt")

# Open the traffic video
cap = cv2.VideoCapture("traffic2.mp4")

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

# Frame dimensions
WIDTH = 540
HEIGHT = 640

# Horizontal counting line
LINE_Y = 400

# Vehicle categories
vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Individual vehicle counters
counts = {
    "Car": 0,
    "Motorcycle": 0,
    "Bus": 0,
    "Truck": 0
}

# Store previously counted vehicle IDs
counted_ids = set()

# Store previous vehicle centre positions
previous_positions = {}

print("Vehicle counting started")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    # Detect and track vehicles
    results = model.track(
    frame,
    persist=True,
    tracker="bytetrack.yaml",
    classes=[2, 3, 5, 7],
    conf=0.25,
    imgsz=480,
    device="cpu",
    verbose=False
)
    

    annotated_frame = results[0].plot()

    boxes = results[0].boxes

    # Check whether tracking IDs are available
    if boxes is not None and boxes.id is not None:

        coordinates = boxes.xyxy.cpu().numpy()
        track_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()

        for box, track_id, class_id in zip(
            coordinates, track_ids, class_ids
        ):

            x1, y1, x2, y2 = map(int, box)

            # Calculate vehicle centre point
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            vehicle_type = vehicle_classes[class_id]

            # Draw the centre point
            cv2.circle(
                annotated_frame,
                (cx, cy),
                5,
                (0, 255, 255),
                -1
            )

            # Check previous position
            if track_id in previous_positions:

                previous_y = previous_positions[track_id]

                # Check crossing in either direction
                crossed_line = (
                    previous_y < LINE_Y <= cy
                    or
                    previous_y > LINE_Y >= cy
                )

                # Count each tracking ID only once
                if crossed_line and track_id not in counted_ids:

                    counts[vehicle_type] += 1
                    counted_ids.add(track_id)

                    print(
                        f"{vehicle_type} counted | "
                        f"ID: {track_id}"
                    )

            # Update previous position
            previous_positions[track_id] = cy

    # Draw the counting line
    cv2.line(
        annotated_frame,
        (0, LINE_Y),
        (WIDTH - 1, LINE_Y),
        (0, 255, 255),
        3
    )

    cv2.putText(
        annotated_frame,
        "Counting Line",
        (WIDTH - 220, LINE_Y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    # Calculate total vehicle count
    total = sum(counts.values())

    # Draw background for the counter
    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (260, 210),
        (0, 0, 0),
        -1
    )

    # Display individual vehicle counts
    y = 40

    for vehicle, count in counts.items():

        cv2.putText(
            annotated_frame,
            f"{vehicle}: {count}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        y += 35

    # Display total count
    cv2.putText(
        annotated_frame,
        f"Total: {total}",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display final video
    cv2.imshow(
        "Vehicle Counting System",
        annotated_frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# Print final results
print("\n--- FINAL VEHICLE COUNT ---")

for vehicle, count in counts.items():
    print(f"{vehicle}: {count}")

print(f"Total Vehicles: {sum(counts.values())}")
