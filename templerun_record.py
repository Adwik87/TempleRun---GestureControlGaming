import cv2
import mediapipe as mp
import csv

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

file = open("templerun_gestures.csv", mode='a', newline='')
writer = csv.writer(file)
header = []
for i in range(21):
    header += [f'x{i}', f'y{i}', f'z{i}']
header.append("label")
writer.writerow(header)

print("Press keys to label gestures and save samples:")
print("l = left")
print("r = right")
print("n = neutral")
print("j = jump")
print("s = slide")
print("q = quit")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    key = cv2.waitKey(1) & 0xFF
    key_char = chr(key).lower() if key != 255 else ''

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            if key_char in ['l', 'r', 'n', 'j', 's']:
                row = []
                for lm in hand_landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z])
                label_map = {'l': 'left', 'r': 'right', 'n': 'neutral', 'j': 'jump', 's': 'slide'}
                row.append(label_map[key_char])
                writer.writerow(row)
                print(f"Saved sample for '{label_map[key_char]}'")

            elif key_char == 'q':
                print("Saving and quitting...")
                cap.release()
                file.close()
                cv2.destroyAllWindows()
                exit()

    cv2.imshow("Record Gestures: Left, Right, Neutral, Jump, Slide", frame)
