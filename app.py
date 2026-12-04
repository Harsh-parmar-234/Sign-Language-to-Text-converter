from flask import Flask, render_template, Response, jsonify, request, send_from_directory
import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time
import pickle
import os
import threading
import queue
import sys
import subprocess
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pyautogui

app = Flask(__name__)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Gesture recognition global parameters
GESTURE_HOLD_TIME = 0.3  # seconds
current_gesture = None
gesture_start_time = None
recognized_text = ""
gesture_history = deque(maxlen=10)

# Global Typing parameters
global_typing_enabled = False

# --- Text-to-Speech Setup ---
tts_queue = queue.Queue()
is_speaking = False

def _tts_worker():
    """Dedicated TTS worker thread — uses subprocess to avoid COM threading hangs."""
    global is_speaking
    while True:
        text = tts_queue.get()
        if text is None:
            break
        is_speaking = True
        try:
            script = f"import pyttsx3; e=pyttsx3.init(); e.setProperty('rate', 150); e.say({repr(text)}); e.runAndWait()"
            subprocess.run([sys.executable, "-c", script], 
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except Exception as e:
            print("TTS error:", e)
        finally:
            is_speaking = False

_tts_thread = threading.Thread(target=_tts_worker, daemon=True)
_tts_thread.start()

def speak_text(text):
    if not text or not text.strip(): return
    if is_speaking: return
    tts_queue.put(text.strip())

# ML-based recognition
MODEL_PATH = "gesture_model.pkl"
SCALER_PATH = "gesture_scaler.pkl"
TRAINING_DATA_PATH = "training_data.pkl"
DATASET_PATH = "gesture_dataset.csv"

ml_model = None
scaler = None

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    with open(MODEL_PATH, 'rb') as f: ml_model = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f: scaler = pickle.load(f)
    print("Loaded trained model!")

saved_training_data = []
saved_training_labels = []
if os.path.exists(TRAINING_DATA_PATH):
    with open(TRAINING_DATA_PATH, 'rb') as f:
        saved = pickle.load(f)
        saved_training_data = saved['data']
        saved_training_labels = saved['labels']

# Training mode variables 
training_mode = False
current_training_letter = None
training_data = []
training_labels = []
samples_collected = 0
SAMPLES_NEEDED = 40

SPACE_GESTURE = 'SPACE'
BACKSPACE_GESTURE = 'BACKSPACE'
ALL_LETTERS = [SPACE_GESTURE, BACKSPACE_GESTURE, 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
               'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
letters_to_train = ALL_LETTERS.copy()

dataset_recording = False
recording_label = None

def is_finger_extended(landmarks, finger_tip, finger_pip):
    return landmarks[finger_tip].y < landmarks[finger_pip].y

def recognize_gesture_rules(hand_landmarks):
    lm = hand_landmarks.landmark
    thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip = 4, 8, 12, 16, 20
    
    thumb_extended = lm[thumb_tip].x < lm[thumb_tip - 2].x
    index_extended = is_finger_extended(lm, index_tip, index_tip - 2)
    middle_extended = is_finger_extended(lm, middle_tip, middle_tip - 2)
    ring_extended = is_finger_extended(lm, ring_tip, ring_tip - 2)
    pinky_extended = is_finger_extended(lm, pinky_tip, pinky_tip - 2)
    
    if not index_extended and not middle_extended and not ring_extended and not pinky_extended:
        if lm[thumb_tip].y > lm[index_tip].y: return 'A'
    if index_extended and middle_extended and ring_extended and pinky_extended and not thumb_extended: return 'B'
    if abs(lm[thumb_tip].x - lm[index_tip].x) < 0.15 and abs(lm[thumb_tip].y - lm[index_tip].y) < 0.15:
        if not index_extended and not middle_extended: return 'C'
    if index_extended and not middle_extended and not ring_extended and not pinky_extended:
        if abs(lm[thumb_tip].x - lm[middle_tip].x) < 0.08: return 'D'
    if not index_extended and not middle_extended and not ring_extended and not pinky_extended:
        if lm[thumb_tip].y < lm[index_tip].y: return 'E'
    if not index_extended and middle_extended and ring_extended and pinky_extended: return 'F'
    if not index_extended and not middle_extended and not ring_extended and pinky_extended: return 'I'
    if index_extended and not middle_extended and not ring_extended and not pinky_extended:
        if thumb_extended and abs(lm[thumb_tip].x - lm[index_tip].x) > 0.15: return 'L'
    if abs(lm[thumb_tip].x - lm[index_tip].x) < 0.05 and abs(lm[thumb_tip].y - lm[index_tip].y) < 0.05: return 'O'
    if index_extended and middle_extended and not ring_extended and not pinky_extended:
        if abs(lm[index_tip].x - lm[middle_tip].x) > 0.05: return 'V'
    if index_extended and middle_extended and ring_extended and not pinky_extended: return 'W'
    if thumb_extended and not index_extended and not middle_extended and not ring_extended and pinky_extended: return 'Y'
    return None

def extract_features(hand_landmarks):
    features = []
    lm = hand_landmarks.landmark
    wrist = lm[0]
    hand_size = np.sqrt((lm[0].x - lm[9].x)**2 + (lm[0].y - lm[9].y)**2 + (lm[0].z - lm[9].z)**2)
    for landmark in lm:
        features.append((landmark.x - wrist.x) / (hand_size + 1e-6))
        features.append((landmark.y - wrist.y) / (hand_size + 1e-6))
        features.append((landmark.z - wrist.z) / (hand_size + 1e-6))
    return np.array(features)

def recognize_gesture_ml(hand_landmarks):
    if ml_model is None or scaler is None: return None
    features = extract_features(hand_landmarks)
    features_scaled = scaler.transform([features])
    prediction = ml_model.predict(features_scaled)
    confidence = ml_model.predict_proba(features_scaled).max()
    return prediction[0] if confidence > 0.6 else None

def train_model():
    global ml_model, scaler, saved_training_data, saved_training_labels
    combined_data = saved_training_data + list(training_data)
    combined_labels = saved_training_labels + list(training_labels)
    
    if len(combined_data) < 10: return False
    
    with open(TRAINING_DATA_PATH, 'wb') as f:
        pickle.dump({'data': combined_data, 'labels': combined_labels}, f)
        
    saved_training_data = combined_data
    saved_training_labels = combined_labels
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(combined_data)
    
    ml_model = RandomForestClassifier(n_estimators=100, random_state=42)
    ml_model.fit(X_scaled, combined_labels)
    
    with open(MODEL_PATH, 'wb') as f: pickle.dump(ml_model, f)
    with open(SCALER_PATH, 'wb') as f: pickle.dump(scaler, f)
    
    return True


# Camera loop generator for Flask
def generate_frames():
    global recognized_text, current_gesture, gesture_start_time, training_mode, samples_collected
    cap = cv2.VideoCapture(0)
    # Give a bit of time for camera to init
    time.sleep(1.0)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        detected_gesture = None
        
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_draw.DrawingSpec(color=(255, 0, 255), thickness=2)
                )
                
                if training_mode:
                    if current_training_letter and samples_collected < SAMPLES_NEEDED:
                        features = extract_features(hand_landmarks)
                        training_data.append(features)
                        training_labels.append(current_training_letter)
                        samples_collected += 1
                        time.sleep(0.05)
                else:
                    if ml_model is not None:
                        detected_gesture = recognize_gesture_ml(hand_landmarks)
                    else:
                        detected_gesture = recognize_gesture_rules(hand_landmarks)

        if not training_mode:
            gesture_history.append(detected_gesture)
            
            valid_history = [g for g in gesture_history if g is not None]
            if len(valid_history) > 0:
                most_common = max(set(valid_history), key=valid_history.count)
                
                # Strict requirement: the gesture must make up at least 70% of the recent valid frames
                if valid_history.count(most_common) > len(valid_history) * 0.7:
                    if most_common == current_gesture:
                        if gesture_start_time and (time.time() - gesture_start_time) >= GESTURE_HOLD_TIME:
                            if most_common == SPACE_GESTURE:
                                recognized_text += ' '
                                if global_typing_enabled:
                                    pyautogui.press('space')
                            elif most_common == BACKSPACE_GESTURE:
                                if recognized_text: recognized_text = recognized_text[:-1]
                                if global_typing_enabled:
                                    pyautogui.press('backspace')
                            else:
                                recognized_text += most_common
                                if global_typing_enabled:
                                    pyautogui.write(most_common.lower())
                            gesture_start_time = None
                    else:
                        current_gesture = most_common
                        gesture_start_time = time.time()
                else:
                    # If there's no highly dominant gesture in the valid history, pause the timer.
                    gesture_start_time = time.time()
            else:
                current_gesture = None
                gesture_start_time = None
                
        # Draw overlay for video feed
        if training_mode:
            cv2.putText(frame, f"TRAINING: {current_training_letter} ({samples_collected}/{SAMPLES_NEEDED})", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/reference_image')
def reference_image():
    return send_from_directory('.', 'sign langauge.png')

@app.route('/api/state', methods=['GET'])
def get_state():
    return jsonify({
        "recognized_text": recognized_text,
        "is_speaking": is_speaking,
        "training_mode": training_mode,
        "current_gesture": current_gesture if current_gesture else "",
        "current_training_letter": current_training_letter if current_training_letter else "",
        "samples_collected": samples_collected,
        "samples_needed": SAMPLES_NEEDED,
        "total_saved_samples": len(saved_training_data),
        "is_model_loaded": ml_model is not None,
        "global_typing_enabled": global_typing_enabled
    })

@app.route('/api/toggle_typing', methods=['POST'])
def toggle_typing():
    global global_typing_enabled
    data = request.json
    global_typing_enabled = data.get('enabled', False)
    return jsonify({"success": True, "global_typing_enabled": global_typing_enabled})

@app.route('/api/action', methods=['POST'])
def action():
    global recognized_text, training_mode, current_training_letter, letters_to_train
    global samples_collected, current_gesture, gesture_history
    global training_data, training_labels
    
    data = request.json
    action_type = data.get('action')
    
    if action_type == 'train_space':
        training_mode = True
        letters_to_train = [SPACE_GESTURE]
        current_training_letter = letters_to_train.pop(0)
        samples_collected = 0
    elif action_type == 'train_backspace':
        training_mode = True
        letters_to_train = [BACKSPACE_GESTURE]
        current_training_letter = letters_to_train.pop(0)
        samples_collected = 0
    elif action_type == 'train_all':
        training_mode = True
        letters_to_train = ALL_LETTERS.copy()
        current_training_letter = letters_to_train.pop(0)
        samples_collected = 0
    elif action_type == 'space':
        recognized_text += " "
    elif action_type == 'backspace':
        if recognized_text: recognized_text = recognized_text[:-1]
    elif action_type == 'clear':
        recognized_text = ""
    elif action_type == 'speak':
        speak_text(recognized_text)
    elif action_type == 'reset':
        current_gesture = None
        gesture_history.clear()
        recognized_text = ""
        training_mode = False
    elif action_type == 'train_next':
        if letters_to_train:
            current_training_letter = letters_to_train.pop(0)
            samples_collected = 0
        else:
            current_training_letter = None # Done with list
    elif action_type == 'train_save':
        if train_model():
            training_mode = False
            current_training_letter = None
    elif action_type == 'train_cancel':
        training_mode = False
        current_training_letter = None
        training_data = []
        training_labels = []

    return jsonify({"success": True})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
