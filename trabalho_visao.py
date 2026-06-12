"""
Trabalho de Visão Computacional
=================================
Requisitos implementados:
  1) Interface interativa (GUI com OpenCV + menu)
  2) Aquisição via câmera
  3a) Metrologia com ArUco (distância em cm/mm)
  3b) Ocarina 3D virtual com ArUco (sons por orifício)
  3c) Realidade Virtual sem marcadores (MediaPipe + objeto 3D na palma)

Dependências:
  pip install opencv-python opencv-contrib-python mediapipe numpy pygame

Uso:
  python trabalho_visao.py
"""

import cv2
import numpy as np
import math
import time
import sys
import os

# ── Pygame para áudio ──────────────────────────────────────────────────────────
try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
    PYGAME_OK = True
except Exception:
    PYGAME_OK = False
    print("[AVISO] pygame não encontrado – sons desativados.")

# ── MediaPipe ──────────────────────────────────────────────────────────────────
try:
    import mediapipe as mp
    MP_OK = True
except Exception:
    MP_OK = False
    print("[AVISO] mediapipe não encontrado – modo RV desativado.")

# ══════════════════════════════════════════════════════════════════════════════
# Geração de sons sintéticos (sem arquivos externos)
# ══════════════════════════════════════════════════════════════════════════════
SAMPLE_RATE = 44100

def _gerar_som(freq: float, duracao: float = 0.4, volume: float = 0.5) -> "pygame.mixer.Sound | None":
    if not PYGAME_OK:
        return None
    n = int(SAMPLE_RATE * duracao)
    t = np.linspace(0, duracao, n, endpoint=False)
    onda = (np.sin(2 * np.pi * freq * t) * 0.6 +
            np.sin(4 * np.pi * freq * t) * 0.2 +
            np.sin(6 * np.pi * freq * t) * 0.1)
    # envelope ADSR suave
    attack = int(0.02 * SAMPLE_RATE)
    release = int(0.1 * SAMPLE_RATE)
    env = np.ones(n)
    env[:attack] = np.linspace(0, 1, attack)
    env[-release:] = np.linspace(1, 0, release)
    onda *= env * volume
    onda_int = (onda * 32767).astype(np.int16)
    stereo = np.column_stack([onda_int, onda_int])
    snd = pygame.sndarray.make_sound(stereo)
    return snd

# Notas da escala pentatônica (Do, Re, Mi, Sol, La, Do')
NOTAS = {
    "Do":  261.63,
    "Re":  293.66,
    "Mi":  329.63,
    "Sol": 392.00,
    "La":  440.00,
    "Do2": 523.25,
}

_cache_sons: dict = {}

def tocar_nota(nome: str):
    if not PYGAME_OK:
        return
    if nome not in _cache_sons:
        _cache_sons[nome] = _gerar_som(NOTAS.get(nome, 440.0))
    snd = _cache_sons[nome]
    if snd:
        snd.play()

# ══════════════════════════════════════════════════════════════════════════════
# Configuração ArUco
# ══════════════════════════════════════════════════════════════════════════════
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50

def _get_aruco():
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    return detector

ARUCO_DETECTOR = _get_aruco()

def detectar_aruco(frame):
    """Retorna (corners, ids) ou ([], None)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = ARUCO_DETECTOR.detectMarkers(gray)
    return corners, ids

def centro_marker(corner):
    """Centro de um único marcador."""
    pts = corner[0]
    cx = int(np.mean(pts[:, 0]))
    cy = int(np.mean(pts[:, 1]))
    return cx, cy

# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO A – Metrologia
# ══════════════════════════════════════════════════════════════════════════════
# O usuário imprime os marcadores ID=0 e ID=1 com tamanho físico conhecido.
# TAMANHO_MARCADOR_CM: lado do marcador impresso em cm.

TAMANHO_MARCADOR_CM = 5.0   # ← ajuste conforme o marcador impresso

class ModuloMetrologia:
    def __init__(self):
        self.unidade = "cm"   # "cm" ou "mm"
        self.px_por_cm = None

    def processar(self, frame):
        h, w = frame.shape[:2]
        corners, ids = detectar_aruco(frame)

        overlay = frame.copy()

        # Título
        cv2.rectangle(overlay, (0, 0), (w, 36), (30, 30, 30), -1)
        cv2.putText(overlay, "METROLOGIA ArUco | [U] unidade | [Q] menu",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        if ids is None or len(ids) < 1:
            cv2.putText(overlay, "Mostre marcadores ArUco ID=0 e ID=1",
                        (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            return overlay

        id_list = ids.flatten().tolist()
        mapa = {id_list[i]: corners[i] for i in range(len(id_list))}

        # Calibração automática: tamanho do marcador em pixels → escala
        for cid, corn in mapa.items():
            pts = corn[0]
            lado_px = np.mean([
                np.linalg.norm(pts[0] - pts[1]),
                np.linalg.norm(pts[1] - pts[2]),
                np.linalg.norm(pts[2] - pts[3]),
                np.linalg.norm(pts[3] - pts[0]),
            ])
            self.px_por_cm = lado_px / TAMANHO_MARCADOR_CM
            break

        # Desenha marcadores detectados
        cv2.aruco.drawDetectedMarkers(overlay, corners, ids)

        # Distância entre ID=0 e ID=1
        if 0 in mapa and 1 in mapa:
            c0 = centro_marker(mapa[0])
            c1 = centro_marker(mapa[1])
            dist_px = math.hypot(c1[0] - c0[0], c1[1] - c0[1])

            if self.px_por_cm and self.px_por_cm > 0:
                dist_cm = dist_px / self.px_por_cm
                dist_mm = dist_cm * 10
                if self.unidade == "cm":
                    txt = f"{dist_cm:.1f} cm"
                else:
                    txt = f"{dist_mm:.1f} mm"
            else:
                txt = f"{dist_px:.0f} px"

            cv2.line(overlay, c0, c1, (0, 255, 80), 2)
            mx, my = (c0[0] + c1[0]) // 2, (c0[1] + c1[1]) // 2
            # Fundo do texto
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cv2.rectangle(overlay, (mx - 4, my - th - 6), (mx + tw + 4, my + 4), (0, 0, 0), -1)
            cv2.putText(overlay, txt, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 80), 2)

            # Pontos nos centros
            cv2.circle(overlay, c0, 6, (255, 100, 0), -1)
            cv2.circle(overlay, c1, 6, (0, 100, 255), -1)

            # Labels IDs
            for cid in [0, 1]:
                if cid in mapa:
                    cx, cy = centro_marker(mapa[cid])
                    cv2.putText(overlay, f"ID={cid}", (cx + 8, cy - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)

        elif len(mapa) == 1:
            cv2.putText(overlay, "Apenas 1 marcador detectado. Adicione ID=1.",
                        (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)

        # Rodapé escala
        if self.px_por_cm:
            cv2.putText(overlay, f"Escala: {self.px_por_cm:.1f} px/cm | Marcador: {TAMANHO_MARCADOR_CM}cm",
                        (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

        return overlay

    def handle_key(self, key):
        if key == ord('u') or key == ord('U'):
            self.unidade = "mm" if self.unidade == "cm" else "cm"


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO B – Ocarina 3D Virtual
# ══════════════════════════════════════════════════════════════════════════════
# Marcadores:
#   ID=10 → posição/âncora da ocarina (referência)
#   ID=11 → furo 1 (Do)
#   ID=12 → furo 2 (Re)
#   ID=13 → furo 3 (Mi)
#   ID=14 → furo 4 (Sol)
#   ID=15 → furo 5 (La)  [bônus]

OCARINA_ANCHOR = 10
OCARINA_FUROS = {11: "Do", 12: "Re", 13: "Mi", 14: "Sol", 15: "La"}
OCARINA_CORES = {
    "Do":  (0,   140, 255),
    "Re":  (0,   220, 180),
    "Mi":  (50,  200,  50),
    "Sol": (230, 180,   0),
    "La":  (200,  50, 200),
}
COBERTO_FRAMES = 6   # qtos frames sem detectar o marcador = "coberto"

def _desenhar_ocarina_3d(frame, cx, cy, raio, cor_corpo=(160, 100, 40)):
    """Desenha uma ocarina estilizada (elipse + bocal) centrada em (cx,cy)."""
    # Corpo principal
    cv2.ellipse(frame, (cx, cy), (raio, int(raio * 0.65)), 0, 0, 360, cor_corpo, -1)
    cv2.ellipse(frame, (cx, cy), (raio, int(raio * 0.65)), 0, 0, 360, (80, 50, 10), 2)

    # Reflexo/brilho
    cv2.ellipse(frame, (cx - raio // 4, cy - raio // 5),
                (raio // 3, raio // 6), -30, 0, 180, (220, 180, 120), -1)

    # Bocal (tubo)
    bx = cx + int(raio * 0.85)
    by = cy - int(raio * 0.15)
    cv2.ellipse(frame, (bx, by), (int(raio * 0.22), int(raio * 0.14)), 20, 0, 360, (120, 70, 20), -1)
    cv2.ellipse(frame, (bx, by), (int(raio * 0.22), int(raio * 0.14)), 20, 0, 360, (60, 30, 5), 2)

    # Sombra inferior
    cv2.ellipse(frame, (cx, cy + int(raio * 0.55)),
                (int(raio * 0.8), int(raio * 0.15)), 0, 0, 360, (60, 40, 10), -1)


def _desenhar_furo(frame, cx, cy, r, coberto, nome_nota, cor):
    """Desenha um furo da ocarina."""
    if coberto:
        # Furo pressionado (escuro com brilho)
        cv2.circle(frame, (cx, cy), r, (20, 15, 10), -1)
        cv2.circle(frame, (cx - r // 3, cy - r // 3), r // 4, (80, 60, 40), -1)
        cv2.circle(frame, (cx, cy), r, cor, 2)
    else:
        # Furo aberto (buraco com gradiente)
        cv2.circle(frame, (cx, cy), r, (30, 20, 10), -1)
        cv2.circle(frame, (cx, cy), r - 2, (10, 8, 5), -1)
        cv2.circle(frame, (cx, cy), r, cor, 2)

    cv2.putText(frame, nome_nota, (cx - 12, cy + r + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, cor, 1)


class ModuloOcarina:
    def __init__(self):
        self.ausente = {fid: 0 for fid in OCARINA_FUROS}
        self.tocando = {fid: False for fid in OCARINA_FUROS}
        self.ultimo_toque = {fid: 0.0 for fid in OCARINA_FUROS}
        self.cooldown = 0.5   # segundos entre ativações repetidas

    def processar(self, frame):
        h, w = frame.shape[:2]
        corners, ids = detectar_aruco(frame)
        overlay = frame.copy()

        # Título
        cv2.rectangle(overlay, (0, 0), (w, 36), (30, 20, 10), -1)
        cv2.putText(overlay, "OCARINA 3D | Cubra os marcadores ArUco para tocar | [Q] menu",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 180, 120), 1)

        id_list = [] if ids is None else ids.flatten().tolist()
        mapa = {}
        if ids is not None:
            mapa = {id_list[i]: corners[i] for i in range(len(id_list))}

        # Posição âncora
        if OCARINA_ANCHOR in mapa:
            ax, ay = centro_marker(mapa[OCARINA_ANCHOR])
        else:
            ax, ay = w // 2, h // 2

        raio_corpo = min(w, h) // 6

        # Desenha corpo da ocarina na âncora
        _desenhar_ocarina_3d(overlay, ax, ay, raio_corpo)

        # Posições relativas dos furos ao redor do corpo
        furos_ids = list(OCARINA_FUROS.keys())
        n_furos = len(furos_ids)
        furos_pos_rel = []
        for i in range(n_furos):
            angulo = math.pi + (i - (n_furos - 1) / 2) * 0.38
            fx = int(ax + math.cos(angulo) * raio_corpo * 0.62)
            fy = int(ay + math.sin(angulo) * raio_corpo * 0.55)
            furos_pos_rel.append((fx, fy))

        agora = time.time()

        for idx, fid in enumerate(furos_ids):
            nome_nota = OCARINA_FUROS[fid]
            cor = OCARINA_CORES[nome_nota]

            # Se o marcador não está visível → "coberto"
            if fid not in mapa:
                self.ausente[fid] = min(self.ausente[fid] + 1, COBERTO_FRAMES + 5)
            else:
                self.ausente[fid] = 0

            coberto = self.ausente[fid] >= COBERTO_FRAMES

            # Posição do furo: usa centro do marcador se visível, senão posição relativa
            if fid in mapa:
                fx, fy = centro_marker(mapa[fid])
            else:
                fx, fy = furos_pos_rel[idx]

            r_furo = max(14, raio_corpo // 5)
            _desenhar_furo(overlay, fx, fy, r_furo, coberto, nome_nota, cor)

            # Toca som ao cobrir
            if coberto and not self.tocando[fid]:
                if agora - self.ultimo_toque[fid] > self.cooldown:
                    tocar_nota(nome_nota)
                    self.ultimo_toque[fid] = agora
                self.tocando[fid] = True
            elif not coberto:
                self.tocando[fid] = False

        # Legenda
        cv2.putText(overlay, "ID=10: ancora | ID=11-15: furos | Cubra o marcador p/ som",
                    (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 140, 100), 1)

        # Indicador de estado dos furos
        for idx, fid in enumerate(furos_ids):
            nome = OCARINA_FUROS[fid]
            cor = OCARINA_CORES[nome]
            estado = "■" if self.tocando[fid] else "□"
            cv2.putText(overlay, f"{estado}{nome}", (8 + idx * 70, h - 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, cor, 1)

        return overlay

    def handle_key(self, key):
        pass


# ══════════════════════════════════════════════════════════════════════════════
# MÓDULO C – Realidade Virtual sem marcadores (MediaPipe + objeto 3D)
# ══════════════════════════════════════════════════════════════════════════════

def _criar_modelo_3d_vertices():
    """Cria vértices de um icosaedro (bola 3D) para renderização wireframe."""
    phi = (1 + math.sqrt(5)) / 2
    verts = np.array([
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [0, -1,  phi], [0,  1,  phi], [0, -1, -phi], [0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=np.float32)
    faces = [
        (0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),
        (1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
        (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),
        (4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1),
    ]
    # Normalizar vértices
    norms = np.linalg.norm(verts, axis=1, keepdims=True)
    verts = verts / norms
    return verts, faces


MODELO_VERTS, MODELO_FACES = _criar_modelo_3d_vertices()

def _projetar_3d(verts, cx, cy, escala, angulo_x, angulo_y, angulo_z):
    """Rotaciona e projeta vértices 3D para 2D."""
    # Matrizes de rotação
    Rx = np.array([[1, 0, 0],
                   [0, math.cos(angulo_x), -math.sin(angulo_x)],
                   [0, math.sin(angulo_x),  math.cos(angulo_x)]])
    Ry = np.array([[ math.cos(angulo_y), 0, math.sin(angulo_y)],
                   [0, 1, 0],
                   [-math.sin(angulo_y), 0, math.cos(angulo_y)]])
    Rz = np.array([[math.cos(angulo_z), -math.sin(angulo_z), 0],
                   [math.sin(angulo_z),  math.cos(angulo_z), 0],
                   [0, 0, 1]])
    R = Rz @ Ry @ Rx
    rot = (R @ verts.T).T

    # Projeção perspectiva simples
    fov = 3.0
    pts2d = []
    for v in rot:
        z = v[2] + fov
        if z < 0.001:
            z = 0.001
        px = int(cx + (v[0] / z) * escala)
        py = int(cy + (v[1] / z) * escala)
        pts2d.append((px, py, v[2]))
    return pts2d


if MP_OK:
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
    _HANDS = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
else:
    _HANDS = None


class ModuloRV:
    def __init__(self):
        self.angulo = [0.0, 0.0, 0.0]
        self.vel = [0.012, 0.018, 0.007]
        self.cor_objeto = (0, 200, 255)

    def processar(self, frame):
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Título
        cv2.rectangle(overlay, (0, 0), (w, 36), (10, 10, 40), -1)
        cv2.putText(overlay, "REALIDADE VIRTUAL | MediaPipe Hand Tracking | [Q] menu",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 200, 255), 1)

        if not MP_OK or _HANDS is None:
            cv2.putText(overlay, "MediaPipe nao instalado! pip install mediapipe",
                        (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 60, 255), 2)
            return overlay

        # Detecção de mãos
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = _HANDS.process(rgb)

        if resultado.multi_hand_landmarks:
            for hand_lm in resultado.multi_hand_landmarks:
                # Desenha esqueleto da mão
                mp_draw.draw_landmarks(
                    overlay, hand_lm,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                # Centro da palma: média dos landmarks 0,5,9,13,17
                palma_ids = [0, 5, 9, 13, 17]
                xs = [hand_lm.landmark[i].x * w for i in palma_ids]
                ys = [hand_lm.landmark[i].y * h for i in palma_ids]
                cx = int(np.mean(xs))
                cy = int(np.mean(ys))

                # Estima tamanho da mão para escala do objeto
                p0 = hand_lm.landmark[0]
                p9 = hand_lm.landmark[9]
                dist_mao = math.hypot((p9.x - p0.x) * w, (p9.y - p0.y) * h)
                escala = max(30, dist_mao * 1.1)

                # Atualiza rotação
                for i in range(3):
                    self.angulo[i] += self.vel[i]

                # Renderiza objeto 3D
                pts2d = _projetar_3d(
                    MODELO_VERTS, cx, cy, escala,
                    self.angulo[0], self.angulo[1], self.angulo[2]
                )

                # Ordena faces por profundidade (painter's algorithm)
                faces_z = []
                for face in MODELO_FACES:
                    z_med = (pts2d[face[0]][2] + pts2d[face[1]][2] + pts2d[face[2]][2]) / 3
                    faces_z.append((z_med, face))
                faces_z.sort(key=lambda x: x[0])

                for z_med, face in faces_z:
                    p0f = (pts2d[face[0]][0], pts2d[face[0]][1])
                    p1f = (pts2d[face[1]][0], pts2d[face[1]][1])
                    p2f = (pts2d[face[2]][0], pts2d[face[2]][1])

                    # Cor com shading por profundidade
                    t = (z_med + 1) / 2
                    t = max(0, min(1, t))
                    cor = (
                        int(self.cor_objeto[0] * (0.3 + 0.7 * t)),
                        int(self.cor_objeto[1] * (0.3 + 0.7 * t)),
                        int(self.cor_objeto[2] * (0.3 + 0.7 * t)),
                    )
                    pts_tri = np.array([p0f, p1f, p2f], dtype=np.int32)
                    cv2.fillPoly(overlay, [pts_tri], cor)
                    cv2.polylines(overlay, [pts_tri], True, (255, 255, 255), 1)

                # Ponto no centro da palma
                cv2.circle(overlay, (cx, cy), 6, (0, 255, 0), -1)
                cv2.putText(overlay, "palma", (cx + 8, cy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        else:
            cv2.putText(overlay, "Mostre a mao para a camera...",
                        (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 180, 255), 2)

        return overlay

    def handle_key(self, key):
        if key == ord('c') or key == ord('C'):
            cores = [(0, 200, 255), (255, 100, 0), (0, 255, 100), (200, 0, 255), (255, 220, 0)]
            idx = (cores.index(self.cor_objeto) + 1) % len(cores) if self.cor_objeto in cores else 0
            self.cor_objeto = cores[idx]


# ══════════════════════════════════════════════════════════════════════════════
# MENU PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def desenhar_menu(frame):
    h, w = frame.shape[:2]
    # Overlay escurecido
    menu = frame.copy()
    cv2.rectangle(menu, (0, 0), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(frame, 0.25, menu, 0.75, 0, menu)

    titulo = "VISAO COMPUTACIONAL"
    subtitulo = "Selecione um modulo:"

    tw, _ = cv2.getTextSize(titulo, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)[0]
    cv2.putText(menu, titulo, ((w - tw) // 2, h // 2 - 130),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 220, 255), 2)

    sw, _ = cv2.getTextSize(subtitulo, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)[0]
    cv2.putText(menu, subtitulo, ((w - sw) // 2, h // 2 - 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1)

    opcoes = [
        ("[1]", "Metrologia ArUco", (0, 200, 120)),
        ("[2]", "Ocarina 3D Virtual", (200, 140, 0)),
        ("[3]", "Realidade Virtual (MediaPipe)", (0, 140, 255)),
        ("[ESC]", "Sair", (120, 120, 120)),
    ]

    for i, (tecla, desc, cor) in enumerate(opcoes):
        y = h // 2 - 30 + i * 52
        # Caixa
        cv2.rectangle(menu, (w // 2 - 220, y - 26), (w // 2 + 220, y + 10), (40, 40, 40), -1)
        cv2.rectangle(menu, (w // 2 - 220, y - 26), (w // 2 + 220, y + 10), cor, 1)
        cv2.putText(menu, tecla, (w // 2 - 210, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)
        cv2.putText(menu, desc, (w // 2 - 140, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1)

    # Rodapé
    rodape = "ArUco: opencv-contrib | Sons: pygame | Hand: mediapipe"
    rw, _ = cv2.getTextSize(rodape, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
    cv2.putText(menu, rodape, ((w - rw) // 2, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1)

    return menu


# ══════════════════════════════════════════════════════════════════════════════
# LOOP PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  TRABALHO DE VISAO COMPUTACIONAL")
    print("  Inicializando camera...")
    print("=" * 60)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERRO] Nao foi possivel abrir a camera.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    modulos = {
        ord('1'): ModuloMetrologia(),
        ord('2'): ModuloOcarina(),
        ord('3'): ModuloRV(),
    }

    modo_atual = None   # None = menu principal
    JANELA = "Visao Computacional"
    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(JANELA, 1280, 720)

    print("\nControles:")
    print("  [1] Metrologia ArUco")
    print("  [2] Ocarina 3D")
    print("  [3] Realidade Virtual")
    print("  [Q] Voltar ao menu")
    print("  [ESC] Sair\n")

    fps_prev = time.time()
    fps_val = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[AVISO] Frame nao capturado.")
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)   # espelho horizontal

        # FPS
        agora = time.time()
        fps_val = 0.9 * fps_val + 0.1 * (1.0 / max(agora - fps_prev, 1e-6))
        fps_prev = agora

        # Renderização
        if modo_atual is None:
            saida = desenhar_menu(frame)
        else:
            modulo = modulos[modo_atual]
            saida = modulo.processar(frame)
            # FPS no canto
            cv2.putText(saida, f"FPS:{fps_val:.0f}", (saida.shape[1] - 90, saida.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

        cv2.imshow(JANELA, saida)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:   # ESC
            break
        elif key == ord('q') or key == ord('Q'):
            modo_atual = None
        elif key in modulos:
            modo_atual = key
            print(f"[INFO] Modo: {key - ord('0')}")
        elif modo_atual is not None and key != 255:
            modulos[modo_atual].handle_key(key)

    cap.release()
    cv2.destroyAllWindows()
    if PYGAME_OK:
        pygame.quit()
    print("\nPrograma encerrado.")


if __name__ == "__main__":
    main()
