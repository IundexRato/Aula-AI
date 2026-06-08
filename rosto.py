import cv2
import mediapipe as mp

# Configuração do MediaPipe para Rosto (Face Mesh)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,           # Número máximo de rostos a reconhecer
    refine_landmarks=True,     # Refina os pontos dos olhos e lábios (adiciona mais precisão)
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Utilitários de desenho do MediaPipe
mp_draw = mp.solutions.drawing_utils
# Estilo de desenho específico para a malha facial (linhas mais finas)
draw_styles = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
texto = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Inverte o frame horizontalmente para efeito de espelho
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Processa o frame com o modelo do rosto
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        # Pega o primeiro rosto detectado
        rosto = results.multi_face_landmarks[0]
        
        # Desenha a malha sutil do rosto na tela
        mp_draw.draw_landmarks(
            image=frame,
            landmark_list=rosto,
            connections=mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=draw_styles.get_default_face_mesh_tesselation_style()
        )

        pts = rosto.landmark
        
        # --- EXEMPLO DE LÓGICA DE CÁLCULO (Igual você fez com os dedos) ---
        # No rosto, os índices dos pontos são fixos (vão de 0 a 477).
        # Ponto 10: Topo da testa (meio)
        # Ponto 152: Centro do queixo
        
        if pts[10].y > pts[152].y:
            texto = "De ponta-cabeca!"
        else:
            texto = "Rosto Detectado"
            
        # Dica: Ponto 13 é o lábio superior e Ponto 14 é o lábio inferior.
        # Você pode calcular a distância entre eles para saber se a boca está aberta!
        distancia_boca = abs(pts[13].y - pts[14].y)
        if distancia_boca > 0.03:  # Valor aproximado, depende da distância da câmera
            texto = "Boca Aberta"

    else:
        texto = "Nenhum rosto"

    # Exibe o texto na tela
    cv2.putText(frame, texto, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Reconhecimento Facial", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()