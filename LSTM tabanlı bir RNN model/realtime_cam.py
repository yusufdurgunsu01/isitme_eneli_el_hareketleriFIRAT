import cv2
import numpy as np
import os
from matplotlib import pyplot as plt
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard 
from sklearn.metrics import multilabel_confusion_matrix, accuracy_score
from tensorflow.keras.models import load_model

# Initialize MediaPipe models using the new Tasks API
HAND_LANDMARKER = None
POSE_LANDMARKER = None
FACE_LANDMARKER = None

def _initialize_mediapipe_models():
    global HAND_LANDMARKER, POSE_LANDMARKER, FACE_LANDMARKER
    
    model_dir = "./mediapipe_models"
    os.makedirs(model_dir, exist_ok=True)
    
    # URLs for MediaPipe model files
    urls = {
        "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    }
    
    # Download models if they don't exist
    for name, url in urls.items():
        path = os.path.join(model_dir, name)
        if not os.path.exists(path):
            print(f"Downloading {name}...")
            import urllib.request
            urllib.request.urlretrieve(url, path)
    
    base_options = lambda p: python.BaseOptions(model_asset_path=os.path.join(model_dir, p))
    
    HAND_LANDMARKER = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=base_options('hand_landmarker.task'),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2
        )
    )
    POSE_LANDMARKER = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=base_options('pose_landmarker_lite.task'),
            running_mode=vision.RunningMode.IMAGE
        )
    )
    FACE_LANDMARKER = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=base_options('face_landmarker.task'),
            running_mode=vision.RunningMode.IMAGE
        )
    )
    print("MediaPipe models initialized successfully!")

# Initialize models
_initialize_mediapipe_models()

def mediapipe_detection(image, model=None):
    """Process image with MediaPipe - model parameter kept for compatibility but not used"""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    
    # Create a results object similar to the old API
    class Results:
        pass
    
    results = Results()
    
    # Detect pose
    pose_result = POSE_LANDMARKER.detect(mp_image)
    results.pose_landmarks = pose_result.pose_landmarks
    
    # Detect face
    face_result = FACE_LANDMARKER.detect(mp_image)
    results.face_landmarks = face_result.face_landmarks
    
    # Detect hands
    hand_result = HAND_LANDMARKER.detect(mp_image)
    results.left_hand_landmarks = None
    results.right_hand_landmarks = None
    
    if hand_result.hand_landmarks:
        for i, hand_landmarks in enumerate(hand_result.hand_landmarks):
            if hand_result.handedness[i][0].category_name == "Left":
                results.left_hand_landmarks = hand_landmarks
            else:
                results.right_hand_landmarks = hand_landmarks
    
    return image, results

def draw_styled_landmarks(image, results):
    """Draw landmarks on image"""
    # Draw pose landmarks
    if results.pose_landmarks:
        for landmark in results.pose_landmarks[0]:
            x = int(landmark.x * image.shape[1])
            y = int(landmark.y * image.shape[0])
            cv2.circle(image, (x, y), 3, (0, 255, 0), -1)
    
    # Draw face landmarks (simplified - just key points)
    if results.face_landmarks:
        for landmark in results.face_landmarks[0][:10]:  # Draw first 10 face landmarks
            x = int(landmark.x * image.shape[1])
            y = int(landmark.y * image.shape[0])
            cv2.circle(image, (x, y), 2, (255, 0, 0), -1)
    
    # Draw left hand landmarks
    if results.left_hand_landmarks:
        for landmark in results.left_hand_landmarks:
            x = int(landmark.x * image.shape[1])
            y = int(landmark.y * image.shape[0])
            cv2.circle(image, (x, y), 3, (0, 0, 255), -1)
    
    # Draw right hand landmarks
    if results.right_hand_landmarks:
        for landmark in results.right_hand_landmarks:
            x = int(landmark.x * image.shape[1])
            y = int(landmark.y * image.shape[0])
            cv2.circle(image, (x, y), 3, (255, 0, 255), -1)

def extract_keypoints(results):
    """Extract keypoints in the same format as the original code"""
    # Left hand: 21 landmarks * 3 (x, y, z)
    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks]).flatten()
    else:
        lh = np.zeros(21*3)
    
    # Right hand: 21 landmarks * 3 (x, y, z)
    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks]).flatten()
    else:
        rh = np.zeros(21*3)
    
    # Face: 468 landmarks * 3 (x, y, z)
    if results.face_landmarks and len(results.face_landmarks) > 0:
        face = np.array([[lm.x, lm.y, lm.z] for lm in results.face_landmarks[0]]).flatten()
        # Pad to 468 if needed
        if len(face) < 468*3:
            face = np.pad(face, (0, 468*3 - len(face)), 'constant')
        face = face[:468*3]
    else:
        face = np.zeros(468*3)
    
    # Pose: 33 landmarks * 4 (x, y, z, visibility)
    if results.pose_landmarks and len(results.pose_landmarks) > 0:
        pose = []
        for lm in results.pose_landmarks[0]:
            pose.extend([lm.x, lm.y, lm.z, getattr(lm, 'visibility', 1.0)])
        pose = np.array(pose)
        # Pad to 33*4 if needed
        if len(pose) < 33*4:
            pose = np.pad(pose, (0, 33*4 - len(pose)), 'constant')
        pose = pose[:33*4]
    else:
        pose = np.zeros(33*4)
    
    return np.concatenate([pose, face, lh, rh])

cap = cv2.VideoCapture(0)

# Model 10 sınıf tanıyor (0-9)
NUM_CLASSES = 10
# Modelin tanıdığı kelimeler
actions = np.array([
    'abla',          # Sınıf 0
    'acele',         # Sınıf 1
    'acikmak',       # Sınıf 2
    'afiyet_olsun',  # Sınıf 3
    'agabey',        # Sınıf 4
    'agac',          # Sınıf 5
    'agir',          # Sınıf 6
    'aglamak',       # Sınıf 7
    'aile',          # Sınıf 8
    'akilli'         # Sınıf 9
])

# Thirty videos worth of data
no_sequence = 30

# Videos are going to be 30 frames in length
sequence_length = 30

label_map = {label:num for num, label in enumerate(actions)}

######################################################################################

# To collect data (commented out - uncomment if needed)

'''
for action in actions:
    for sequence in range(no_sequence):
        try:
            os.makedirs(os.path.join('MP_DATA', action, str(sequence)))
        except:
            pass

for action in actions:
    # Loop through sequences aka videos
    for sequence in range(no_sequence):
        #Loop through video length aka sequence length
        for frame_num in range(sequence_length):
            # Read feed
            ret, frame = cap.read()
            if not ret:
                break

            #Make detections
            image, results = mediapipe_detection(frame)
            
            # Draw landmarks
            draw_styled_landmarks(image, results)

            # Apply collection logic
            if frame_num == 0:
                cv2.putText(image, 'SHARING COLLECTION', (120,200),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),4,cv2.LINE_AA)                                       
                cv2.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence),(15,12),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1,cv2.LINE_AA)
                cv2.waitKey(2000)
            else:
                cv2.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence),(15,12),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1,cv2.LINE_AA)       

            # Show to screen
            cv2.imshow('OpenCV Feed', image)

            # Export keypoints
            keypoints = extract_keypoints(results)
            npy_path = os.path.join('MP_DATA', action, str(sequence), str(frame_num))
            np.save(npy_path, keypoints)      

            # Break gracefully
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

cap.release()
cv2.destroyAllWindows()
'''

##########################################################################

# Data loading section - only needed for training, skip for real-time detection
# Uncomment below if you need to load training data

'''
sequences, labels = [], []
for action in actions:    
    for sequence in range(no_sequence):  
        window = []
        for frame_num in range(sequence_length):
            res = np.load(os.path.join('MP_DATA', action, str(sequence), "{}.npy".format(frame_num)))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)           
Y = to_categorical(labels).astype(int)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.05)

###################################################################

#Building and Training LSTM Neural Network

log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,1662)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

# For compiling the model

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
model.fit(X_train, Y_train, epochs=500, callbacks=[tb_callback])

####################################################################

# Making Predictions

test_preds = model.predict(X_test)

# Saving Model

model.save('action.h5')
'''

# Load the pre-trained model for real-time detection
print("Loading model...")
MODEL_PATH = os.path.join('retrain_balanced_542', 'sign_language_542.keras')
MEAN_PATH = os.path.join('retrain_balanced_542', 'norm_mean.npy')
STD_PATH = os.path.join('retrain_balanced_542', 'norm_std.npy')

model = load_model(MODEL_PATH)
print("Model loaded successfully!")

# Load normalization parameters if they exist
try:
    mean = np.load(MEAN_PATH).reshape(-1)
    std = np.load(STD_PATH).reshape(-1)
    USE_NORMALIZATION = True
    print("Normalization parameters loaded.")
except:
    USE_NORMALIZATION = False
    print("No normalization parameters found. Proceeding without normalization.")

#####################################################################

# Testing 

# Visualization colors (not used in current implementation but kept for compatibility)
colors = [(245,117,16),(117,245,16),(16,117,245),(245,16,117),(16,245,117)]

# Detection
sequence = []
sentence = []
threshold = 0.5  # Threshold for 10 classes
res = np.zeros(NUM_CLASSES)  # Match number of classes (10)

print("Starting camera feed... Press 'q' to quit.")

while cap.isOpened():
    # Read feed
    ret, frame = cap.read()
    if not ret:
        break

    #Make detections
    image, results = mediapipe_detection(frame)
            
    # Draw landmarks
    draw_styled_landmarks(image, results)

    # 2. Prediction logic
    keypoints = extract_keypoints(results)
    
    # Normalize if normalization parameters are available
    if USE_NORMALIZATION:
        keypoints = (keypoints - mean) / std
    
    sequence.insert(0, keypoints)
    sequence = sequence[:30]

    if len(sequence) == 30:
        input_data = np.expand_dims(sequence, axis=0)  # shape (1, 30, 1662)
        res = model.predict(input_data, verbose=0)[0]             # shape (NUM_CLASSES,)
        predicted_class = np.argmax(res)
        confidence = res[predicted_class]
        print(f"Predicted Class: {predicted_class}, Confidence: {confidence:.4f}, Action: {actions[predicted_class]}")

    # 3. Viz logic - only show top prediction if above threshold
    if res[np.argmax(res)] > threshold:
        predicted_action = actions[np.argmax(res)]
        if len(sentence) > 0:
            if predicted_action != sentence[-1]:
                sentence.append(predicted_action)
        else:
            sentence.append(predicted_action)

    if len(sentence) > 5:
        sentence = sentence[-5:]

    # Show top 5 predictions instead of all classes
    top5_indices = np.argsort(res)[-5:][::-1]
    top5_probs = res[top5_indices]
    top5_actions = actions[top5_indices]
    
    # Display top prediction
    cv2.rectangle(image, (0,0), (640,40), (245,117,16), -1)
    if len(sentence) > 0:
        cv2.putText(image, f'{sentence[-1]} ({res[np.argmax(res)]:.2f})', (3,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
    
    # Show top 5 predictions on the side
    for i, (idx, prob, action) in enumerate(zip(top5_indices, top5_probs, top5_actions)):
        y_pos = 60 + i * 25
        cv2.putText(image, f'{i+1}. {action[:20]}: {prob:.3f}', (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)

    # Show to screen
    cv2.imshow('OpenCV Feed', image)

    # Break gracefully
    if cv2.waitKey(10) & 0xFF == ord('q'):  # If 'q' is pressed
        break

cap.release()  # Release the webcam
cv2.destroyAllWindows()  # Close all OpenCV windows
