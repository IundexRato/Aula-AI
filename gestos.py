import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

texto = ""

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        mao = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, mao, mp_hands.HAND_CONNECTIONS)

        altura, largura, _ = frame.shape
        pts = mao.landmark

        indicador = pts[8].y < pts[6].y
        medio = pts[12].y < pts[10].y
        anelar = pts[16].y < pts[14].y
        mindinho = pts[20].y < pts[18].y
        polegar = pts[4].x > pts[3].x

        if indicador and not medio and not anelar and not mindinho and not polegar:
            texto = "1"
        elif indicador and medio and not anelar and not mindinho and not polegar:
            texto = "2"
        elif indicador and medio and not anelar and not mindinho and polegar:
            texto = "3"
        elif indicador and medio and anelar and not mindinho and not polegar:
            texto = "3"
        elif indicador and medio and anelar and not mindinho and polegar:
            texto = "4"
        elif indicador and medio and anelar and mindinho and not polegar:
            texto = "4"
        elif indicador and medio and anelar and mindinho and polegar:
            texto = "5"
        else:
            texto=""
        
    cv2.putText(frame, texto, (10, 70),
    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    cv2.imshow("Gestos", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()