import cv2, mediapipe as mp, csv
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
cap = cv2.VideoCapture(0)
label = "Hello"
file = open("psl_dataset.csv","a",newline="")
writer = csv.writer(file)
while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            row=[]
            for lm in hand.landmark:
                row.extend([lm.x,lm.y,lm.z])
            row.append(label)
            writer.writerow(row)
    cv2.imshow("Dataset Collection",frame)
    if cv2.waitKey(1)&0xFF==ord('q'):
        break
cap.release()
file.close()
cv2.destroyAllWindows()
