import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import math
import os
import ssl
import urllib.request

# Directory where this script lives (for model path)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


class FaceAnalyzer:
    def __init__(self):
        model_path = os.path.join(SCRIPT_DIR, "face_landmarker.task")
        if not os.path.exists(model_path):
            print("Downloading face landmarker model...")
            print("This may take a moment...")
            model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
            try:
                req = urllib.request.Request(model_url)
                with urllib.request.urlopen(req, context=ssl_context) as response:
                    with open(model_path, "wb") as out_file:
                        out_file.write(response.read())
                print("Model downloaded successfully!")
            except Exception as e:
                print(f"Error downloading model: {e}")
                print("\nPlease manually download the model and save as:")
                print(f"  {model_path}")
                raise

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=vision.RunningMode.VIDEO,
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

        # Landmark indices (MediaPipe Face Landmarker – same topology as Face Mesh)
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        self.LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
        self.LEFT_EYEBROW = [276, 283, 300, 293, 296, 334, 295, 285]
        self.RIGHT_EYEBROW = [46, 53, 52, 65, 55, 70, 63, 105]

        self.blink_count = 0
        self.last_blink_time = 0
        self.blink_rate_window = []
        self.baseline_ear = None
        self.baseline_mar = None
        self.baseline_eyebrow_h = None
        self.history_length = 30
        self.stress_history = []
        self.hesitation_history = []
        self.tension_history = []

    def calculate_distance(self, p1, p2):
        return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

    def get_ear(self, landmarks, indices):
        v1 = self.calculate_distance(landmarks[indices[1]], landmarks[indices[5]])
        v2 = self.calculate_distance(landmarks[indices[2]], landmarks[indices[4]])
        h = self.calculate_distance(landmarks[indices[0]], landmarks[indices[3]])
        if h == 0:
            return 0
        return (v1 + v2) / (2.0 * h)

    def get_mar(self, landmarks, indices):
        p_upper = landmarks[13]
        p_lower = landmarks[14]
        p_left = landmarks[61]
        p_right = landmarks[291]
        v = self.calculate_distance(p_upper, p_lower)
        h = self.calculate_distance(p_left, p_right)
        if h == 0:
            return 0
        return v / h

    def get_eyebrow_height(self, landmarks):
        n = len(landmarks)
        if n > 474:
            l_eye_c = landmarks[473]
            r_eye_c = landmarks[468]
        else:
            # Fallback: use eye region centers
            l_eye_c = landmarks[362]  # left eye left
            r_eye_c = landmarks[33]   # right eye right
        l_brow_mid = landmarks[334]
        r_brow_mid = landmarks[105]
        dist_l = self.calculate_distance(l_eye_c, l_brow_mid)
        dist_r = self.calculate_distance(r_eye_c, r_brow_mid)
        return (dist_l + dist_r) / 2.0
        
    def get_head_pose(self, landmarks, img_w, img_h):
        indices = [1, 152, 33, 263, 61, 291]
        face_3d = []
        face_2d = []
        for idx in indices:
            lm = landmarks[idx]
            x, y = int(lm.x * img_w), int(lm.y * img_h)
            face_2d.append([x, y])
            face_3d.append([x, y, lm.z])
        face_2d = np.array(face_2d, dtype=np.float64)
        face_3d = np.array(face_3d, dtype=np.float64)
        focal_length = 1 * img_w
        cam_matrix = np.array([
            [focal_length, 0, img_h / 2],
            [0, focal_length, img_w / 2],
            [0, 0, 1],
        ])
        dist_matrix = np.zeros((4, 1), dtype=np.float64)
        try:
            success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
            if not success:
                return 0, 0, 0
            rmat, _ = cv2.Rodrigues(rot_vec)
            angles, mtxR, mtxQ, Q, x, y, z = cv2.RQDecomp3x3(rmat)
            x, y, z = x * 360, y * 360, z * 360
            return x, y, z
        except Exception:
            return 0, 0, 0

    def analyze(self):
        cap = cv2.VideoCapture(0)
        frame_count = 0

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            image = cv2.flip(image, 1)
            img_h, img_w, _ = image.shape
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

            # Timestamp in ms for VIDEO mode
            frame_count += 1
            timestamp_ms = int(time.time() * 1000) % (2 ** 31)

            try:
                detection_result = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)
            except Exception:
                detection_result = None

            if detection_result and detection_result.face_landmarks:
                for face_landmarks in detection_result.face_landmarks:
                    # Draw mesh (with OpenCV; drawing_utils not in this mediapipe build)
                    image = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
                    conns = vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
                    for conn in conns:
                        i, j = conn.start, conn.end
                        if i < len(face_landmarks) and j < len(face_landmarks):
                            p1 = (int(face_landmarks[i].x * img_w), int(face_landmarks[i].y * img_h))
                            p2 = (int(face_landmarks[j].x * img_w), int(face_landmarks[j].y * img_h))
                            cv2.line(image, p1, p2, (200, 200, 200), 1)

                    landmarks = face_landmarks
                    n_landmarks = len(landmarks)
                    if n_landmarks < 300:
                        continue
                    
                    left_ear = self.get_ear(landmarks, self.LEFT_EYE)
                    right_ear = self.get_ear(landmarks, self.RIGHT_EYE)
                    avg_ear = (left_ear + right_ear) / 2.0

                    if self.baseline_ear is None:
                        self.baseline_ear = avg_ear
                    is_blinking = avg_ear < (self.baseline_ear * 0.75)
                    if is_blinking and (time.time() - self.last_blink_time > 0.2):
                        self.blink_count += 1
                        self.last_blink_time = time.time()
                        self.blink_rate_window.append(time.time())

                    self.blink_rate_window = [t for t in self.blink_rate_window if time.time() - t < 60]
                    blink_rate = len(self.blink_rate_window)

                    mar = self.get_mar(landmarks, self.LIPS)
                    if self.baseline_mar is None:
                        self.baseline_mar = mar
                    lip_tension = max(0, self.baseline_mar - mar) * 10
            
                    eyebrow_h = self.get_eyebrow_height(landmarks)
                    if self.baseline_eyebrow_h is None:
                        self.baseline_eyebrow_h = eyebrow_h
                    eyebrow_movement = abs(eyebrow_h - self.baseline_eyebrow_h) * 100

                    pitch, yaw, roll = self.get_head_pose(landmarks, img_w, img_h)

                    stress_score = (blink_rate / 30.0) * 0.4 + (lip_tension * 2.0) + (eyebrow_movement * 0.5)
                    stress_score = min(10.0, stress_score)
                    hesitation_score = 0
                    if abs(yaw) > 15 or pitch > 10:
                        hesitation_score += 4.0
                    if blink_rate > 40:
                        hesitation_score += 2.0
                    hesitation_score = min(10.0, hesitation_score)
                    tension_score = (stress_score + hesitation_score) / 2.0 + (eyebrow_movement * 2.0)
                    tension_score = min(10.0, tension_score)

                    self.stress_history.append(stress_score)
                    self.hesitation_history.append(hesitation_score)
                    self.tension_history.append(tension_score)
                    if len(self.stress_history) > self.history_length:
                        self.stress_history.pop(0)
                    if len(self.hesitation_history) > self.history_length:
                        self.hesitation_history.pop(0)
                    if len(self.tension_history) > self.history_length:
                        self.tension_history.pop(0)

                    avg_stress = sum(self.stress_history) / len(self.stress_history)
                    avg_hesitation = sum(self.hesitation_history) / len(self.hesitation_history)
                    avg_tension = sum(self.tension_history) / len(self.tension_history)

                    y_start = 50
                    line_height = 40
                    colors = {
                        "Stress": (0, 0, 255) if avg_stress > 6 else (0, 255, 0),
                        "Hesitation": (0, 255, 255) if avg_hesitation > 6 else (0, 255, 0),
                        "Tension": (255, 0, 255) if avg_tension > 6 else (0, 255, 0),
                    }
                    cv2.putText(
                        image, f"Stress: {avg_stress:.1f}/10", (20, y_start),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, colors["Stress"], 2,
                    )
                    cv2.putText(
                        image, f"Hesitation: {avg_hesitation:.1f}/10", (20, y_start + line_height),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, colors["Hesitation"], 2,
                    )
                    cv2.putText(
                        image, f"Emo. Tension: {avg_tension:.1f}/10", (20, y_start + line_height * 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, colors["Tension"], 2,
                    )
                    cv2.putText(
                        image, f"Blinks/min: {blink_rate}", (20, y_start + line_height * 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1,
                    )
                    cv2.putText(
                        image, f"Pitch: {pitch:.0f} Yaw: {yaw:.0f}", (20, y_start + line_height * 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1,
                    )

            cv2.imshow("Face Expression Analyzer", image)
            if cv2.waitKey(5) & 0xFF == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
        self.face_landmarker.close()

if __name__ == "__main__":
    analyzer = FaceAnalyzer()
    analyzer.analyze()
