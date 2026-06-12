import os
import cv2
import cv2.aruco as aruco
import numpy as np
import sys
import time
import math
import mediapipe as mp
import pygame
import urllib.request
from mediapipe.tasks import python as _mpt
from mediapipe.tasks.python import vision as _mpv

MAX_NUM_HANDS = 3
MARKER_CM = 2.9    # tamanho real do marcador impresso em cm

try:
    import trimesh
    import pyrender
    PYRENDER_OK = True
except Exception:
    PYRENDER_OK = False

_skull_scene = None
_skull_renderer = None
_skull_mesh_node = None

# ── Dependências do pygame ────────────────────────────────────
try:
    pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
    PYGAME_OK = True
except Exception:
    PYGAME_OK = False
    print("[AVISO] pygame não encontrado. Sons desativados.")

try:
    _MP_API = "legacy" if hasattr(mp, "solutions") else "new"
    MP_OK = True
except Exception:
    MP_OK = False
    _MP_API = None
    print("[AVISO] mediapipe não encontrado. Modo (3) desativado.")

# ── Geração de sons ───────────────────────────────────────────
NOTE_FREQS = {"DO": 261.63, "RE": 293.66, "MI": 329.63, "FA": 349.23, "SOL": 392.00, "LA": 440.00, "SI": 493.88}
HOLE_NOTES = ["DO", "RE", "MI", "FA", "SOL", "LA", "SI"]
pygame.mixer.music.load("mao-zedong-propaganda-music-red-sun-in-the-sky.mp3")

def _make_tone(freq):
    sr, dur = 44100, 0.5
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    w = (np.sin(2 * np.pi * freq * t) * 0.6 * 32767).astype(np.int16)
    a, r = int(0.01 * sr), int(0.1 * sr)
    w[:a]  = (w[:a]  * np.linspace(0, 1, a)).astype(np.int16)
    w[-r:] = (w[-r:] * np.linspace(1, 0, r)).astype(np.int16)
    if w.ndim == 1:
        w = np.column_stack((w, w))
    return pygame.sndarray.make_sound(w)

SOUNDS = {n: _make_tone(f) for n, f in NOTE_FREQS.items()} if PYGAME_OK else {}

# ── Configuração ArUco ────────────────────────────────────────
ARUCO_DICT = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
_params = aruco.DetectorParameters()
_params.adaptiveThreshWinSizeMin    = 3
_params.adaptiveThreshWinSizeMax    = 23
_params.adaptiveThreshWinSizeStep   = 4
_params.minMarkerPerimeterRate      = 0.02
_params.maxMarkerPerimeterRate      = 4.0
_params.polygonalApproxAccuracyRate = 0.04
_params.cornerRefinementMethod      = aruco.CORNER_REFINE_SUBPIX
ARUCO_DETECTOR = aruco.ArucoDetector(ARUCO_DICT, _params)

ID_MET_A      = 0   # metrologia marcador A
ID_MET_B      = 1   # metrologia marcador B
ID_OCR_BASE   = 7   # ocarina base
ID_HOLE_START = 0   # furos IDs 0-6

# ── Utilitários ───────────────────────────────────────────────
def marker_center(corners):
    c = corners[0][0]  # shape (4, 2)
    return int(c[:, 0].mean()), int(c[:, 1].mean())

def txt(img, text, pos, scale=0.7, color=(0,255,0), thickness=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def detect(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = ARUCO_DETECTOR.detectMarkers(gray)
    result = {}
    if ids is not None:
        for i, mid in enumerate(ids.flatten()):
            result[int(mid)] = corners[i]
    return result

# ── Modo 1: Metrologia ────────────────────────────────────────
def mode_metrologia(cap):
    print("\n[METROLOGIA] Marcadores ID 0 e ID 1 | Q=sair\n")

    def left_edge(corners):
        c = corners[0]
        sorted_by_x = c[np.argsort(c[:, 0])]
        left_two = sorted_by_x[:2]
        return (int(np.mean(left_two[:, 0])), int(np.mean(left_two[:, 1])))

    def marker_size_px(corners):
        c = corners[0]
        sides = [np.linalg.norm(c[i] - c[(i+1) % 4]) for i in range(4)]
        return np.mean(sides)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        found = detect(frame)

        for mid in [ID_MET_A, ID_MET_B]:
            if mid in found:
                aruco.drawDetectedMarkers(frame, [found[mid]], np.array([[mid]]))

        if ID_MET_A in found and ID_MET_B in found:
            ea = left_edge(found[ID_MET_A])
            eb = left_edge(found[ID_MET_B])
            size_a = marker_size_px(found[ID_MET_A])
            size_b = marker_size_px(found[ID_MET_B])
            avg_size = (size_a + size_b) / 2

            dist_px = math.dist(ea, eb)
            dist = (dist_px * MARKER_CM / avg_size) if avg_size else 0.0

            cv2.circle(frame, ea, 6, (0, 200, 255), -1)
            cv2.circle(frame, eb, 6, (0, 200, 255), -1)
            cv2.line(frame, ea, eb, (0, 200, 255), 2)

            mp2 = ((ea[0] + eb[0]) // 2, (ea[1] + eb[1]) // 2)
            label = f"{dist:.1f} cm"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame,
                          (mp2[0]-tw//2-4, mp2[1]-th-6),
                          (mp2[0]+tw//2+4, mp2[1]+2),
                          (0, 0, 0), -1)
            txt(frame, label, (mp2[0]-tw//2, mp2[1]-2))

        else:
            msg = ("Aponte tambem o segundo marcador"
                   if (ID_MET_A in found or ID_MET_B in found)
                   else "Aponte os marcadores ID 0 e ID 1")
            txt(frame, msg, (10, 30), color=(0, 100, 255))

        txt(frame, "METROLOGIA | Q=sair", (10, frame.shape[0]-10),
            scale=0.5, color=(180, 180, 180))
        cv2.imshow("Metrologia", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

# ── Modo 2: Ocarina ───────────────────────────────────────────
def draw_flute(frame, found):
    hole_ids = sorted([mid for mid in found.keys() if mid != ID_OCR_BASE])

    if len(hole_ids) < 2:
        return

    first_id = hole_ids[0]
    last_id  = hole_ids[-1]

    p1 = marker_center([found[first_id]])
    p2 = marker_center([found[last_id]])

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    comprimento = math.hypot(dx, dy)

    if comprimento < 10:
        return

    ux = dx / comprimento
    uy = dy / comprimento
    px = -uy
    py = ux
    largura = 30

    a = (int(p1[0] + px*largura), int(p1[1] + py*largura))
    b = (int(p1[0] - px*largura), int(p1[1] - py*largura))
    c = (int(p2[0] - px*largura), int(p2[1] - py*largura))
    d = (int(p2[0] + px*largura), int(p2[1] + py*largura))
    corpo = np.array([a, b, c, d])

    overlay = frame.copy()
    cv2.fillConvexPoly(overlay, corpo, (70, 160, 210))
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.polylines(frame, [corpo], True, (20, 20, 20), 2)

    for mid in hole_ids:
        cx, cy = marker_center([found[mid]])
        cv2.circle(frame, (cx, cy), 12, (20, 20, 20), -1)
        cv2.circle(frame, (cx, cy), 8, (0, 0, 0), -1)

    cv2.circle(frame, p1, 16, (220, 220, 220), 2)
    cv2.circle(frame, p2, 16, (220, 220, 220), 2)

def mode_ocarina(cap):
    print("\n[OCARINA] Base=ID7 | Furos=ID0-6 | Cubra para tocar | Q=sair\n")

    cooldown = {}
    COOL = 0.4

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        found = detect(frame)
        draw_flute(frame, found)

        if ID_OCR_BASE in found:
            aruco.drawDetectedMarkers(frame, [found[ID_OCR_BASE]], np.array([[ID_OCR_BASE]]))
            bx, by = marker_center([found[ID_OCR_BASE]])
            txt(frame, "OCARINA", (bx - 35, by - 20), scale=0.6, color=(255, 220, 50))

        nota_ativa = None

        for i in range(len(HOLE_NOTES)):
            hid = ID_HOLE_START + i
            note = HOLE_NOTES[i]

            if hid in found:
                aruco.drawDetectedMarkers(frame, [found[hid]], np.array([[hid]]))
                cx, cy = marker_center([found[hid]])
                txt(frame, note, (cx - 15, cy - 20), scale=0.9, color=(140, 140, 140), thickness=2)
            else:
                if ID_OCR_BASE in found:
                    now = time.time()
                    if PYGAME_OK and (now - cooldown.get(hid, 0)) > COOL:
                        SOUNDS[note].play()
                        cooldown[hid] = now
                    nota_ativa = note

            cor = (140, 140, 140) if hid in found else (0, 220, 100)
            sufixo = (" << tampado" if hid not in found and ID_OCR_BASE in found else "")
            txt(frame, f"ID {hid} -> {note}{sufixo}", (10, 60 + i * 26),
                scale=0.48, color=cor, thickness=1)

        status = (f"Tocando: {nota_ativa}" if nota_ativa else
                  ("Ocarina pronta" if ID_OCR_BASE in found
                   else f"Aponte marcador ID {ID_OCR_BASE}"))
        txt(frame, status, (10, 30),
            color=(0, 255, 100) if ID_OCR_BASE in found else (0, 100, 255))
        txt(frame, "OCARINA | Q=sair", (10, frame.shape[0]-10), scale=0.5, color=(180, 180, 180))
        cv2.imshow("Ocarina", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

# ── Modo 3: AR com MediaPipe + modelo 3D ──────────────────────

_model_scene = None
_model_renderer = None
_model_node = None

HAND_CONN = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(19,20),(18,19),(0,17)
]

def _find_model_file():
    formatos = (".glb", ".gltf", ".obj")
    base_dir = os.path.dirname(os.path.abspath(__file__))

    print("[AR] Procurando modelo em:", base_dir)

    encontrados = []

    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.lower().endswith(formatos):
                encontrados.append(os.path.join(root, file))

    if not encontrados:
        print("[AR] Nenhum modelo .glb, .gltf ou .obj encontrado.")
        return None

    print("[AR] Modelos encontrados:")
    for e in encontrados:
        print(" -", e)

    # prioridade: GLB > GLTF > OBJ
    for ext in [".glb", ".gltf", ".obj"]:
        for e in encontrados:
            if e.lower().endswith(ext):
                print("[AR] Usando modelo:", e)
                return e

    return encontrados[0]


def _load_model(w, h):
    global _model_scene, _model_renderer, _model_node

    if not PYRENDER_OK:
        print("[ERRO] pyrender/trimesh não instalado.")
        return

    path = _find_model_file()

    if path is None:
        print("[ERRO] Modelo 3D não encontrado.")
        return

    try:
        ext = os.path.splitext(path)[1].lower()

        if ext == ".obj":
            mesh = trimesh.load(path, force="mesh", process=False)
        else:
            mesh = trimesh.load(path, force="mesh", process=False)

        mesh.apply_translation(-mesh.centroid)

        maior = mesh.extents.max()
        if maior > 0:
            mesh.apply_scale(1.0 / maior)

        # Ajuste de rotação inicial
        rot = trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])
        mesh.apply_transform(rot)

        pr_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=True)

        _model_scene = pyrender.Scene(
            bg_color=[0, 0, 0, 0],
            ambient_light=[0.6, 0.6, 0.6]
        )

        _model_node = _model_scene.add(pr_mesh)

        light = pyrender.DirectionalLight(color=[1, 1, 1], intensity=4.0)
        _model_scene.add(light, pose=np.eye(4))

        light2 = pyrender.DirectionalLight(color=[0.8, 0.8, 0.8], intensity=2.0)
        pose2 = np.array([
            [1, 0, 0, 0.5],
            [0, 1, 0, 0.5],
            [0, 0, 1, 1],
            [0, 0, 0, 1]
        ], dtype=np.float64)
        _model_scene.add(light2, pose=pose2)

        _model_renderer = pyrender.OffscreenRenderer(300, 300)

        print("[OK] Modelo 3D carregado:", os.path.basename(path))

    except Exception as e:
        import traceback
        traceback.print_exc()
        print("[ERRO] Falha ao carregar modelo:", e)


def _render_model(frame, cx, cy, size, angle=0.0):
    global _model_scene, _model_renderer, _model_node

    if _model_scene is None or _model_renderer is None:
        return False

    try:
        c, s = math.cos(angle), math.sin(angle)

        rot_y = np.array([
            [ c, 0, s, 0],
            [ 0, 1, 0, 0],
            [-s, 0, c, 0],
            [ 0, 0, 0, 1]
        ], dtype=np.float64)

        _model_scene.set_pose(_model_node, rot_y)

        # remove câmera antiga
        for node in list(_model_scene.nodes):
            if node.camera is not None:
                _model_scene.remove_node(node)

        cam = pyrender.PerspectiveCamera(yfov=np.pi / 3)

        cam_pose = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 2.5],
            [0, 0, 0, 1]
        ], dtype=np.float64)

        _model_scene.add(cam, pose=cam_pose)

        render_size = max(120, size * 2)

        _model_renderer.viewport_width = render_size
        _model_renderer.viewport_height = render_size

        color, _ = _model_renderer.render(_model_scene)

        render_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)

        gray = cv2.cvtColor(render_bgr, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)

        mask_inv = cv2.bitwise_not(mask)

        h, w = frame.shape[:2]
        half = render_size // 2

        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, cx + half)
        y2 = min(h, cy + half)

        roi_w = x2 - x1
        roi_h = y2 - y1

        if roi_w <= 0 or roi_h <= 0:
            return False

        patch = cv2.resize(render_bgr, (roi_w, roi_h))
        mask_r = cv2.resize(mask, (roi_w, roi_h))
        mask_inv_r = cv2.resize(mask_inv, (roi_w, roi_h))

        bg = cv2.bitwise_and(
            frame[y1:y2, x1:x2],
            frame[y1:y2, x1:x2],
            mask=mask_inv_r
        )

        fg = cv2.bitwise_and(
            patch,
            patch,
            mask=mask_r
        )

        frame[y1:y2, x1:x2] = cv2.add(bg, fg)

        return True

    except Exception as e:
        print("[ERRO render modelo]", e)
        return False


def _draw_on_hand(frame, landmarks, w, h, angle):
    palm = [0, 5, 9, 13, 17]

    cx = int(np.mean([landmarks[i].x * w for i in palm]))
    cy = int(np.mean([landmarks[i].y * h for i in palm]))

    hand_len = math.dist(
        (landmarks[0].x * w, landmarks[0].y * h),
        (landmarks[9].x * w, landmarks[9].y * h)
    )

    size = max(40, int(hand_len * 0.8))
    pos_y = cy - int(hand_len * 0.15)

    _render_model(frame, cx, pos_y, size, angle)

    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)


def mode_ar_mediapipe(cap):
    if not MP_OK:
        print("[ERRO] mediapipe não instalado.")
        return

    print("\n[AR] Mostre a mão aberta | Q=sair\n")

    angle = 0.0

    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6
    )

    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    _load_model(w0, h0)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        if res.multi_hand_landmarks:
            for lms in res.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame,
                    lms,
                    mp.solutions.hands.HAND_CONNECTIONS
                )

                _draw_on_hand(frame, lms.landmark, w, h, angle)

            angle += 0.03

        else:
            txt(frame, "Mostre sua mao aberta", (10, 40), color=(0, 100, 255))

        txt(frame, "AR | Q=sair", (10, h - 10), scale=0.5, color=(180, 180, 180))

        cv2.imshow("Realidade Aumentada", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    hands.close()
    cv2.destroyAllWindows()

# ── Gera marcadores ───────────────────────────────────────────
def generate_markers():
    ids = [(ID_MET_A, "marcador_met_0.png"), (ID_MET_B, "marcador_met_1.png"),
           (ID_OCR_BASE, "marcador_ocarina_base.png")]
    ids += [(ID_HOLE_START+i, f"marcador_furo_{i+1}.png") for i in range(7)]
    print("\n[MARCADORES]")
    for mid, fname in ids:
        cv2.imwrite(fname, cv2.aruco.generateImageMarker(ARUCO_DICT, mid, 200))
        print(f"  {fname}  (ID={mid})")
    print(f"\nImprima com tamanho real = {MARKER_CM} cm")
    input("ENTER para continuar...")

# ── CLI ───────────────────────────────────────────────────────
MENU = """
╔══════════════════════════════════════════╗
║  [1] Metrologia ArUco  (IDs 0 e 1)       ║
║  [2] Ocarina Virtual   (IDs 0-7)         ║
║  [3] Realidade Virtual (MediaPipe)       ║
║  [4] Gerar marcadores ArUco (PNG)        ║
║  [0] Sair                                ║
╚══════════════════════════════════════════╝"""

def main():
    cap = None
    for idx in range(3):
        c = cv2.VideoCapture(idx)
        if c.isOpened():
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            print(f"Câmera aberta (índice {idx})")
            cap = c; break
        c.release()
    if cap is None:
        try: cap = cv2.VideoCapture(int(input("Índice da câmera: ")))
        except Exception: print("Erro ao abrir câmera."); sys.exit(1)

    print(f"pygame: {'OK' if PYGAME_OK else 'desativado'} | mediapipe: {'OK' if MP_OK else 'desativado'}")
    while True:
        print(MENU)
        c = input("Opção: ").strip()
        if   c == "1": mode_metrologia(cap)
        elif c == "2": mode_ocarina(cap)
        elif c == "3": mode_ar_mediapipe(cap)
        elif c == "4": generate_markers()
        elif c == "0": print("Até logo!"); break
        else: print("Opção inválida.")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()