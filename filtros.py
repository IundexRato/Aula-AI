import cv2
import numpy as np
import mediapipe as mp

# --- CONFIGURAÇÃO DOS BOTÕES ESCALONÁVEIS ---
botoes = [
    {"id": "texture_mapping", "texto": "Texture Mapping", "ativo": False},
    {"id": "face_stretch", "texto": "Face Stretch", "ativo": False},
    {"id": "glass_fitting", "texto": "Glass Fitting", "ativo": False}
]

LARGURA_BOTAO = 160
ALTURA_BOTAO = 40
ESPACAMENTO = 10

def gerenciar_clique(event, x, y, flags, param):
    global botoes
    if event == cv2.EVENT_LBUTTONDOWN:
        for b in botoes:
            if b["x1"] <= x <= b["x2"] and b["y1"] <= y <= b["y2"]:
                b["ativo"] = not b["ativo"]
                break

# --- CONFIGURAÇÃO DO MEDIAPIPE ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
cv2.namedWindow("Reconhecimento Facial")
cv2.setMouseCallback("Reconhecimento Facial", gerenciar_clique)

texto = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    altura_frame, largura_frame, _ = frame.shape
    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        rosto = results.multi_face_landmarks[0]
        pts = rosto.landmark

        # Lógica de Orientação Básica
        if pts[10].y > pts[152].y:
            texto = "De ponta-cabeca!"
        else:
            texto = "Rosto Detectado"

        # --- 1. BOTÃO 1: FACE PAINTING / TEXTURE MAPPING ---
        if next(b for b in botoes if b["id"] == "texture_mapping")["ativo"]:
            # Mapeia um polígono ao redor dos olhos e nariz para criar a pintura facial
            # Selecionamos pontos específicos da bochecha e testa para criar a máscara
            indices_mascara = [116, 123, 147, 213, 192, 376, 433, 352, 345, 10]
            pontos_pintura = []
            for idx in indices_mascara:
                x = int(pts[idx].x * largura_frame)
                y = int(pts[idx].y * altura_frame)
                pontos_pintura.append([x, y])
            
            # Desenha uma máscara semitransparente colorida (ciano) sobre a pele
            overlay = frame.copy()
            cv2.fillPoly(overlay, [np.array(pontos_pintura, np.int32)], (255, 255, 0))
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        # --- 2. BOTÃO 2: FACE STRETCH / CARICATURE (OLHOS GIGANTES) ---
        if next(b for b in botoes if b["id"] == "face_stretch")["ativo"]:
            # Criamos um efeito de distorção de lente (stretch) nos centros dos olhos (pontos 159 e 386)
            for idx_olho in [159, 386]:
                cx = int(pts[idx_olho].x * largura_frame)
                cy = int(pts[idx_olho].y * altura_frame)
                raio = 40  # Área de alcance da distorção
                
                # Região de Interesse (ROI) ao redor do olho
                x1, y1 = max(0, cx - raio), max(0, cy - raio)
                x2, y2 = min(largura_frame, cx + raio), min(altura_frame, cy + raio)
                
                if (x2 - x1) > 0 and (y2 - y1) > 0:
                    olho_roi = frame[y1:y2, x1:x2]
                    # Redimensiona para ficar maior (stretch) e depois recorta para encaixar de volta
                    olho_grande = cv2.resize(olho_roi, (0,0), fx=1.3, fy=1.3, interpolation=cv2.INTER_LINEAR)
                    h_g, w_g, _ = olho_grande.shape
                    # Centraliza o recorte expandido de volta na tela
                    start_y = (h_g - (y2 - y1)) // 2
                    start_x = (w_g - (x2 - x1)) // 2
                    frame[y1:y2, x1:x2] = olho_grande[start_y:start_y+(y2-y1), start_x:start_x+(x2-x1)]

        # --- 3. BOTÃO 3: GLASS FITTING EFFECT ---
        if next(b for b in botoes if b["id"] == "glass_fitting")["ativo"]:
            # Pontos externos dos olhos para escala e rotação (33 e 263)
            x_dir, y_dir = int(pts[33].x * largura_frame), int(pts[33].y * altura_frame)
            x_esq, y_esq = int(pts[263].x * largura_frame), int(pts[263].y * altura_frame)
            
            # Centro do nariz (ponto 6) para apoiar os óculos
            x_nariz, y_nariz = int(pts[6].x * largura_frame), int(pts[6].y * altura_frame)
            
            # Calcula dinamicamente o tamanho do óculos baseado na distância entre os seus olhos
            dist_olhos = int(((x_esq - x_dir)**2 + (y_esq - y_dir)**2)**0.5)
            raio_lente = int(dist_olhos * 0.35)
            
            # Desenha as duas lentes ovais (Óculos de Sol Aviador)
            overlay_oculos = frame.copy()
            cv2.circle(overlay_oculos, (x_dir + int(raio_lente*0.3), y_dir), raio_lente, (20, 20, 20), -1)
            cv2.circle(overlay_oculos, (x_esq - int(raio_lente*0.3), y_esq), raio_lente, (20, 20, 20), -1)
            # Desenha a ponte dos óculos sobre o nariz
            cv2.line(overlay_oculos, (x_dir, y_dir), (x_esq, y_esq), (100, 100, 100), 3)
            
            # Mescla com transparência para parecer vidro fumê
            cv2.addWeighted(overlay_oculos, 0.7, frame, 0.3, 0, frame)

    else:
        texto = "Nenhum rosto"

    # --- RENDERIZAR OS BOTÕES COORDENADOS ---
    for i, b in enumerate(botoes):
        x1 = ESPACAMENTO
        y1 = altura_frame - ((i + 1) * (ALTURA_BOTAO + ESPACAMENTO))
        x2 = x1 + LARGURA_BOTAO
        y2 = y1 + ALTURA_BOTAO
        
        b["x1"], b["y1"], b["x2"], b["y2"] = x1, y1, x2, y2
        cor_botao = (0, 200, 0) if b["ativo"] else (60, 60, 60)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), cor_botao, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
        cv2.putText(frame, b["texto"], (x1 + 10, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # Exibe o status do texto original
    cv2.putText(frame, texto, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Reconhecimento Facial", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()