import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands

# Se quiser reconhecer as duas mãos ao mesmo tempo na tela, mude max_num_hands para 2
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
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

    if results.multi_hand_landmarks and results.multi_handedness:
        # Pegamos os pontos da mão e a informação de qual mão é (Esquerda/Direita)
        mao = results.multi_hand_landmarks[0]
        label_mao = results.multi_handedness[0].classification[0].label  # 'Left' ou 'Right'
        
        mp_draw.draw_landmarks(frame, mao, mp_hands.HAND_CONNECTIONS)

        pts = mao.landmark

        # 1. Lógica dos 4 dedos (idêntica para ambas as mãos: ponta mais alta que a junta)
        indicador = 1 if pts[8].y < pts[6].y else 0
        medio     = 1 if pts[12].y < pts[10].y else 0
        anelar    = 1 if pts[16].y < pts[14].y else 0
        mindinho  = 1 if pts[20].y < pts[18].y else 0

        # 2. Lógica do Polegar (Inverte dependendo da mão por causa do espelhamento)
        # Como o frame foi flipado, 'Left' no MediaPipe funciona como a nossa mão direita real na tela
        if label_mao == "Left":
            polegar = 1 if pts[4].x > pts[3].x else 0
        else:
            polegar = 1 if pts[4].x < pts[3].x else 0

        # 3. Guardando todos os dedos na sua variável única (Lista)
        # Ordem: [Polegar, Indicador, Médio, Anelar, Mindinho]
        dedos = [polegar, indicador, medio, anelar, mindinho]

        # 4. Calculando a quantidade de dedos abertos de forma simples
        total_dedos = sum(dedos)
        
        # Agora você pode usar a lógica que sugeriu para exibir na tela!
        if total_dedos == 1:
            # Se quiser saber exatamente QUAL dedo está aberto:
            if dedos[0] == 1: texto = "1 (Polegar)"
            elif dedos[1] == 1: texto = "1 (Indicador)"
            elif dedos[2] == 1: texto = "1 (Medio)"
            elif dedos[3] == 1: texto = "1 (Anelar)"
            elif dedos[4] == 1: texto = "1 (Mindinho)"
            else: texto = "1"
        elif total_dedos == 2:
            texto = "2"
        elif total_dedos == 3:
            texto = "3"
        elif total_dedos == 4:
            texto = "4"
        elif total_dedos == 5:
            texto = "5"
        else:
            texto = "0"

    cv2.putText(frame, texto, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Gestos", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()