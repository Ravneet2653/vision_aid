import cv2
from deepface import DeepFace
import csv
from datetime import datetime
import time
import winsound  # for beep sound (Windows)
from plyer import notification  # for popup notifications

def main():
    # Define pain-related emotions
    pain_related = ['sad', 'angry', 'fear']

    # Load Haar Cascade face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Start video capture from webcam
    cap = cv2.VideoCapture(0)

    # Open CSV file to log emotions
    with open('emotion_log.csv', mode='a', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(['Timestamp', 'Detected Emotion', 'Mapped Emotion'])

        # Set start time
        start_time = time.time()
        duration = 8  # seconds
        pain_start_time = None  # Track when pain starts
        pain_threshold = 3       # Trigger alert if pain lasts > 3 sec

        while True:
            current_time = time.time()
            elapsed_time = current_time - start_time

            # Stop after 8 seconds
            if elapsed_time > duration:
                print("✅ 8 seconds completed. Stopping...")
                break

            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame.")
                break

            # Convert frame to grayscale and RGB
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

            # Detect faces
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

            for (x, y, w, h) in faces:
                face_roi = rgb[y:y + h, x:x + w]

                try:
                    # Analyze emotion
                    result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                    dominant_emotion = result[0]['dominant_emotion']
                    mapped_emotion = "pain" if dominant_emotion in pain_related else dominant_emotion

                    # Log to CSV
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    csv_writer.writerow([timestamp, dominant_emotion, mapped_emotion])
                    print(f"{timestamp} | {dominant_emotion} → {mapped_emotion}")

                    # Check for pain duration
                    if mapped_emotion == "pain":
                        if pain_start_time is None:
                            pain_start_time = current_time  # start counting
                        elif (current_time - pain_start_time) >= pain_threshold:
                            # Trigger alert
                            print("🚨 Pain detected for more than 3 seconds!")
                            winsound.Beep(1000, 500)  # Beep at 1000 Hz for 0.5 sec
                            notification.notify(
                                title="Pain Alert!",
                                message="Pain detected continuously for 3+ seconds.",
                                timeout=3
                            )
                            pain_start_time = None  # reset after alert
                    else:
                        pain_start_time = None  # reset if emotion changes

                    # Draw on frame
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(frame, mapped_emotion, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

                except Exception as e:
                    print("⚠ Emotion detection failed:", e)

            # Display frame
            cv2.imshow('Pain Detection', frame)

            # Exit if 'q' is pressed manually (optional)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("❎ Manual exit.")
                break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
