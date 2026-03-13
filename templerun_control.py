import cv2
import mediapipe as mp
import joblib
import pyautogui
import time

model = joblib.load("templerun_gesture_model.pkl")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

control_enabled = False
last_action_time = 0
action_delay = 0.3  # seconds

print("Press 't' to toggle control ON/OFF")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    key = cv2.waitKey(1) & 0xFF
    if key != 255:
        key_char = chr(key).lower()
        if key_char == 't':
            control_enabled = not control_enabled
            print("Control:", "ON" if control_enabled else "OFF")
        elif key_char == 'q':
            print("Exiting...")
            break

    gesture = "No Hand"

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        features = []
        for lm in hand_landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z])

        try:
            gesture = model.predict([features])[0]
        except:
            gesture = "Unknown"

        current_time = time.time()
        if control_enabled and current_time - last_action_time > action_delay:
            if gesture == "left":
                pyautogui.press('left')
                print("Left key pressed")
                last_action_time = current_time
            elif gesture == "right":
                pyautogui.press('right')
                print("Right key pressed")
                last_action_time = current_time
            elif gesture == "jump":
                pyautogui.press('up')   # jump key
                print("Jump key pressed")
                last_action_time = current_time
            elif gesture == "slide":
                pyautogui.press('down') # slide key
                print("Slide key pressed")
                last_action_time = current_time

    cv2.putText(frame, f"Gesture: {gesture}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Control: {'ON' if control_enabled else 'OFF'}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 255) if control_enabled else (0, 0, 255), 2)

    cv2.imshow("Temple Run Gesture Control", frame)

cap.release()
cv2.destroyAllWindows()
