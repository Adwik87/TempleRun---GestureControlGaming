import cv2
import mediapipe as mp
import pyautogui
import joblib

# Screen resolution
screen_w, screen_h = pyautogui.size()

# Load model
model = joblib.load("gesture_model.pkl")

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # Set width (optional)
cap.set(4, 480)  # Set height (optional)

# Control flag
control_enabled = False

print("🖱️ Gesture Mouse Running. Press 't' to toggle, 'q' to quit.")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('t'):
        control_enabled = not control_enabled
        print("🟢 Control:", "ON" if control_enabled else "OFF")
    elif key == ord('q'):
        break

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        # Extract 63 features
        features = []
        for lm in hand.landmark:
            features.extend([lm.x, lm.y, lm.z])

        # Predict gesture
        gesture = model.predict([features])[0]

        # Get fingertip (index finger)
        x = hand.landmark[8].x * screen_w
        y = hand.landmark[8].y * screen_h

        if control_enabled:
            if gesture == "move":
                pyautogui.moveTo(x, y)  # Fastest: no duration
            elif gesture == "left_click":
                pyautogui.click()
            elif gesture == "right_click":
                pyautogui.click(button='right')
            elif gesture == "scroll":
                pyautogui.scroll(100)

    # Feedback
    cv2.putText(frame, f"Gesture: {gesture}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Control: {'ON' if control_enabled else 'OFF'}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Fast Gesture Mouse", frame)

cap.release()
cv2.destroyAllWindows()
