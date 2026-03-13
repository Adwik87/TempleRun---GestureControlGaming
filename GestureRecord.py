import cv2
import mediapipe as mp
import csv

# === Setup MediaPipe Hands ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# === Open webcam ===
cap = cv2.VideoCapture(0)

# === Prepare CSV file ===
file = open("gesture_samples.csv", mode='w', newline='')
writer = csv.writer(file)

# Write header: x0, y0, z0, ..., x20, y20, z20, label
header = []
for i in range(21):
    header += [f'x{i}', f'y{i}', f'z{i}']
header.append("label")
writer.writerow(header)

# === Label mappings ===
label_map = {
    'l': "left_click",
    'r': "right_click",
    'm': "move",
    's': "scroll",
    'n': "neutral"
}

print("🎬 Recording started...")
print("➡ Press keys: l, r, m, s, n to save gesture")
print("❌ Press 'q' to quit and save CSV")

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    key = cv2.waitKey(1) & 0xFF
    key_char = chr(key).lower() if key != 255 else ''

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            if key_char in label_map:
                row = []
                for lm in hand_landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z])
                row.append(label_map[key_char])
                writer.writerow(row)
                print(f"✅ Saved sample for '{label_map[key_char]}'")

    if key_char == 'q':
        print("💾 Quitting and saving CSV...")
        break

    cv2.imshow("Gesture Recorder", frame)

# === Cleanup ===
cap.release()
file.close()
cv2.destroyAllWindows()
print("✅ gesture_samples.csv saved successfully.")
