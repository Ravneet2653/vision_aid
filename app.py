# import cv2
# import mediapipe as mp
# import numpy as np
# import threading
# import time
# from flask import Flask, render_template
# from flask_socketio import SocketIO

# app = Flask(__name__)
# socketio = SocketIO(app, cors_allowed_origins="*")

# # Mediapipe setup
# mp_face_mesh = mp.solutions.face_mesh
# face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# def eye_aspect_ratio(eye_landmarks):
#     A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
#     B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
#     C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
#     return (A + B) / (2.0 * C)

# def blink_gaze_loop():
#     print("Starting camera...")
#     cap = cv2.VideoCapture(0)
    
#     if not cap.isOpened():
#         print("Error: Could not open camera")
#         return
        
#     print("Camera opened successfully!")
    
#     base_EAR, threshold = None, 0.22
#     frame_count, blink_detected = 0, False
#     focused_card = None
#     gaze_point = (320, 240)  # Default center point
#     last_selection_time = 0
#     selection_cooldown = 2.0  # 2 seconds between selections

#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             print("Failed to read frame")
#             break
            
#         # Flip frame horizontally for mirror effect
#         frame = cv2.flip(frame, 1)
#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         results = face_mesh.process(rgb)
#         h, w, _ = frame.shape

#         if results.multi_face_landmarks:
#             landmarks = [(int(pt.x * w), int(pt.y * h)) for pt in results.multi_face_landmarks[0].landmark]

#             # Eyes for blink detection
#             left_eye_idx = [33, 160, 158, 133, 153, 144]
#             right_eye_idx = [362, 385, 387, 263, 373, 380]
#             left_eye = np.array([landmarks[i] for i in left_eye_idx])
#             right_eye = np.array([landmarks[i] for i in right_eye_idx])
#             EAR = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

#             # Iris center for gaze tracking
#             left_iris = np.array([landmarks[i] for i in [468, 469, 470, 471]])
#             right_iris = np.array([landmarks[i] for i in [473, 474, 475, 476]])
#             gaze_point = ((np.mean(left_iris, axis=0) + np.mean(right_iris, axis=0)) // 2).astype(int)

#             # Map gaze to 6 grid cards (2 rows × 3 cols)
#             col = max(0, min(2, int(gaze_point[0] / (w / 3))))
#             row = max(0, min(1, int(gaze_point[1] / (h / 2))))
#             card_index = row * 3 + col + 1
#             focused_card = card_index

#             # Initialize base EAR
#             if base_EAR is None:
#                 base_EAR = EAR
#                 threshold = base_EAR * 0.75

#             # Blink detection
#             current_time = time.time()
#             if EAR < threshold:
#                 frame_count += 1
#             else:
#                 if (frame_count >= 3 and not blink_detected and 
#                     current_time - last_selection_time > selection_cooldown):
#                     print(f"Blink → Select Card {focused_card}")
#                     socketio.emit("icon_selected", {"icon": focused_card})
#                     blink_detected = True
#                     last_selection_time = current_time
#                 frame_count = 0
#                 blink_detected = False

#             # Draw eye landmarks for debugging
#             for idx in left_eye_idx + right_eye_idx:
#                 cv2.circle(frame, landmarks[idx], 2, (0, 255, 255), -1)

#         # Show gaze point and focused card info
#         cv2.circle(frame, tuple(gaze_point), 8, (0, 255, 0), -1)
        
#         # Draw grid overlay
#         cv2.line(frame, (w//3, 0), (w//3, h), (255, 0, 0), 2)
#         cv2.line(frame, (2*w//3, 0), (2*w//3, h), (255, 0, 0), 2)
#         cv2.line(frame, (0, h//2), (w, h//2), (255, 0, 0), 2)
        
#         # Show focused card
#         if focused_card:
#             cv2.putText(frame, f"Looking at Card: {focused_card}", 
#                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
#         cv2.imshow("Eye Gaze + Blink Detection", frame)

#         if cv2.waitKey(1) & 0xFF == 27:  # ESC key
#             break

#     cap.release()
#     cv2.destroyAllWindows()

# @app.route('/')
# def dashboard():
#     return render_template('dashboard.html')

# if __name__ == '__main__':
#     # Start camera in a separate thread
#     camera_thread = threading.Thread(target=blink_gaze_loop, daemon=True)
#     camera_thread.start()
    
#     print("Starting Flask server...")
#     socketio.run(app, debug=True, host='0.0.0.0', port=5000, use_reloader=False)


import cv2
import mediapipe as mp
import numpy as np
import threading
import time
from datetime import datetime
from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO, emit

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# Store alerts in memory (use database in production)
alerts_log = []
patients = {
    "patient_1": {
        "name": "Margaret Smith",
        "room": "A101",
        "status": "stable"
    }
}

# Your existing mediapipe and blink detection code...
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

def eye_aspect_ratio(eye_landmarks):
    A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    return (A + B) / (2.0 * C)

def send_caregiver_alert(selection, patient_id="patient_1"):
    """Send alert to caregiver dashboard"""
    alert_data = {
        "id": len(alerts_log) + 1,
        "patient_id": patient_id,
        "patient_name": patients[patient_id]["name"],
        "room": patients[patient_id]["room"],
        "selection": selection,
        "timestamp": datetime.now().isoformat(),
        "priority": "urgent" if selection in ["Pain", "Washroom Needed"] else "normal",
        "status": "new"
    }
    
    alerts_log.insert(0, alert_data)  # Add to beginning of list
    
    # Send to caregiver dashboard via SocketIO
    socketio.emit('new_patient_alert', alert_data, room='caregivers')
    
    print(f"🚨 ALERT SENT: {alert_data['patient_name']} needs {selection}")

def blink_gaze_loop():
    print("Starting camera...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
        
    print("Camera opened successfully!")
    
    base_EAR, threshold = None, 0.22
    frame_count, blink_detected = 0, False
    focused_card = None
    gaze_point = (320, 240)
    last_selection_time = 0
    selection_cooldown = 3.0  # 3 seconds between selections
    
    # Card mapping
    card_options = {
        1: "Hungry/Thirsty",
        2: "Pain",
        3: "Noise Discomfort",
        4: "Light Discomfort", 
        5: "Temperature Discomfort",
        6: "Washroom Needed"
    }

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame")
            break
            
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        h, w, _ = frame.shape

        if results.multi_face_landmarks:
            landmarks = [(int(pt.x * w), int(pt.y * h)) for pt in results.multi_face_landmarks[0].landmark]

            # Eye detection for blink
            left_eye_idx = [33, 160, 158, 133, 153, 144]
            right_eye_idx = [362, 385, 387, 263, 373, 380]
            left_eye = np.array([landmarks[i] for i in left_eye_idx])
            right_eye = np.array([landmarks[i] for i in right_eye_idx])
            EAR = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

            # Gaze tracking
            left_iris = np.array([landmarks[i] for i in [468, 469, 470, 471]])
            right_iris = np.array([landmarks[i] for i in [473, 474, 475, 476]])
            gaze_point = ((np.mean(left_iris, axis=0) + np.mean(right_iris, axis=0)) // 2).astype(int)

            # Map to grid
            col = max(0, min(2, int(gaze_point[0] / (w / 3))))
            row = max(0, min(1, int(gaze_point[1] / (h / 2))))
            card_index = row * 3 + col + 1
            focused_card = card_index

            if base_EAR is None:
                base_EAR = EAR
                threshold = base_EAR * 0.75

            # Blink detection with caregiver alert
            current_time = time.time()
            if EAR < threshold:
                frame_count += 1
            else:
                if (frame_count >= 3 and not blink_detected and 
                    current_time - last_selection_time > selection_cooldown):
                    
                    selected_option = card_options.get(focused_card, "Unknown")
                    print(f"Blink → Select Card {focused_card}: {selected_option}")
                    
                    # Send to patient dashboard
                    socketio.emit("icon_selected", {"icon": focused_card})
                    
                    # Send alert to caregiver dashboard
                    send_caregiver_alert(selected_option)
                    
                    blink_detected = True
                    last_selection_time = current_time
                frame_count = 0
                blink_detected = False

        # Visual feedback
        cv2.circle(frame, tuple(gaze_point), 8, (0, 255, 0), -1)
        cv2.line(frame, (w//3, 0), (w//3, h), (255, 0, 0), 2)
        cv2.line(frame, (2*w//3, 0), (2*w//3, h), (255, 0, 0), 2)
        cv2.line(frame, (0, h//2), (w, h//2), (255, 0, 0), 2)
        
        if focused_card:
            cv2.putText(frame, f"Looking at: {card_options.get(focused_card, 'Unknown')}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Eye Gaze + Blink Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

@app.route('/')
def patient_dashboard():
    return render_template('dashboard.html')

@app.route('/caregiver')
def caregiver_dashboard():
    return render_template('caregiver.html')

@app.route('/api/alerts')
def get_alerts():
    return jsonify(alerts_log)

@socketio.on('connect')
def handle_connect():
    print('Client connected')

@socketio.on('join_caregiver')
def handle_join_caregiver():
    """Allow caregiver to join caregiver room"""
    join_room('caregivers')
    emit('status', {'msg': 'Joined caregiver dashboard'})

@socketio.on('mark_alert_seen')
def handle_alert_seen(data):
    """Mark alert as seen by caregiver"""
    alert_id = data.get('alert_id')
    for alert in alerts_log:
        if alert['id'] == alert_id:
            alert['status'] = 'seen'
            break
    emit('alert_updated', {'alert_id': alert_id, 'status': 'seen'}, room='caregivers')

if __name__ == '__main__':
    from flask_socketio import join_room
    
    camera_thread = threading.Thread(target=blink_gaze_loop, daemon=True)
    camera_thread.start()
    
    print("Starting Flask server...")
    socketio.run(app, debug=True, host='0.0.0.0', port=5000, use_reloader=False)