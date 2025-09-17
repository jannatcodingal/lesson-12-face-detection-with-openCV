import cv2
import numpy as np
import math

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# Load pre-trained models for facial features
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: could not open camera.")
    exit()

def calculate_eye_aspect_ratio(eye_points):
    """
    Calculate eye aspect ratio to determine if eyes are open or closed
    """
    # Calculate distances between vertical eye landmarks
    A = math.dist(eye_points[1], eye_points[5])
    B = math.dist(eye_points[2], eye_points[4])
    
    # Calculate distance between horizontal eye landmarks
    C = math.dist(eye_points[0], eye_points[3])
    
    # Eye aspect ratio
    ear = (A + B) / (2.0 * C)
    return ear

def detect_emotion(face_roi, gray_face, face_rect):
    """
    Detect emotion based on facial features analysis
    """
    x, y, w, h = face_rect
    emotions = []
    confidence = 0
    
    # Detect eyes
    eyes = eye_cascade.detectMultiScale(gray_face, 1.1, 5)
    
    # Detect smile
    smiles = smile_cascade.detectMultiScale(gray_face, 1.8, 20)
    
    # Calculate face proportions for emotion detection
    face_center_x = x + w/2
    face_center_y = y + h/2
    
    # Analyze eye features
    eye_states = []
    for (ex, ey, ew, eh) in eyes:
        eye_center_x = x + ex + ew/2
        eye_center_y = y + ey + eh/2
        
        # Check if eyes are wide open
        if eh > h/5:
            eye_states.append("wide_open")
        # Check if eyes are looking up/down
        elif eye_center_y < face_center_y - h/10:
            eye_states.append("looking_up")
        elif eye_center_y > face_center_y + h/10:
            eye_states.append("looking_down")
        else:
            eye_states.append("normal")
    
    # Emotion detection logic
    # Happy - smile detected and normal eyes
    if len(smiles) > 0 and "normal" in eye_states:
        emotions.append(("Happy", 85))
    
    # Surprised - wide open eyes, no smile, eyebrows might be raised
    if "wide_open" in eye_states and len(smiles) == 0:
        emotions.append(("Surprised", 80))
    
    # Sad - looking down, no smile
    if "looking_down" in eye_states and len(smiles) == 0:
        emotions.append(("Sad", 75))
    
    # Angry - eyes looking down, tense facial expression
    if "looking_down" in eye_states and len(eyes) >= 2 and len(smiles) == 0:
        emotions.append(("Angry", 70))
        
    # Fear - wide open eyes, looking up
    if "wide_open" in eye_states and "looking_up" in eye_states:
        emotions.append(("Fear", 75))
    
    # Disgust - combination of angry and surprised features
    if ("wide_open" in eye_states or "looking_down" in eye_states) and len(smiles) == 0:
        emotions.append(("Disgust", 65))
    
    # Neutral - normal eyes, no strong features
    if len(emotions) == 0 and len(eyes) >= 2:
        emotions.append(("Neutral", 90))
    
    # If we can't detect eyes, make a guess based on mouth
    if len(emotions) == 0:
        if len(smiles) > 0:
            emotions.append(("Happy", 60))
        else:
            emotions.append(("Neutral", 50))
    
    # Return the emotion with highest confidence
    emotions.sort(key=lambda x: x[1], reverse=True)
    return emotions[0] if emotions else ("Unknown", 0)

# Emotion color mapping
emotion_colors = {
    "Happy": (0, 255, 255),      # Yellow
    "Sad": (255, 0, 0),          # Blue
    "Angry": (0, 0, 255),        # Red
    "Surprised": (0, 165, 255),  # Orange
    "Fear": (128, 0, 128),       # Purple
    "Disgust": (0, 128, 0),      # Green
    "Neutral": (255, 255, 255),  # White
    "Unknown": (128, 128, 128)   # Gray
}

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: failed to capture image.")
        break
        
    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    for (x, y, w, h) in faces:
        # Extract the face ROI for emotion detection
        face_roi = frame[y:y+h, x:x+w]
        gray_face = gray[y:y+h, x:x+w]
        
        # Detect emotion
        emotion, confidence = detect_emotion(face_roi, gray_face, (x, y, w, h))
        
        # Get color for this emotion
        color = emotion_colors.get(emotion, (255, 255, 255))
        
        # Draw rectangle around face with emotion color
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Display emotion text above the face rectangle
        cv2.putText(frame, f"{emotion} ({confidence}%)", (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Add emotion indicator (circle)
        cv2.circle(frame, (x + w - 10, y + 10), 8, color, -1)
    
    # Add instructions and emotion legend to the screen
    cv2.putText(frame, "Press 'q' to quit", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Display emotion color legend
    legend_y = 60
    for emotion, color in emotion_colors.items():
        cv2.putText(frame, emotion, (10, legend_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.circle(frame, (120, legend_y - 5), 5, color, -1)
        legend_y += 25
    
    cv2.imshow("Advanced Face and Emotion Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()