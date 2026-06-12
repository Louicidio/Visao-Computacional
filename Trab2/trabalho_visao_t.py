
# Visão Computacional — versão simplificada

import os
import sys
import math
import time

import cv2
import cv2.aruco as aruco
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

# ──────────────────────────────── stderr filter ────────────────────────────────
class _StderrFilter:
    _SKIP = ("QFont::", "qt.qpa", "libpng warning", "QObject", "GLib",
             "WARNING:", "UserWarning", "DeprecationWarning")
    def __init__(self, real): self._r = real
    def write(self, t):
        for ln in t.splitlines(keepends=True):
            if not any(s in ln for s in self._SKIP): self._r.write(ln)
    def flush(self): self._r.flush()
    def fileno(self): return self._r.fileno()
sys.stderr = _StderrFilter(sys.__stderr__)

# ──────────────────────────────── pygame / sons ────────────────────────────────
try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=256)
    PYGAME_OK = True
except Exception:
    PYGAME_OK = False

NOTAS_FREQUENCIAS = {
    "DO":  261.63, "RE":  293.66, "MI":  329.63,
    "FA":  349.23, "SOL": 392.00, "LA":  440.00,
}
FUROS_NOTAS = ["DO", "RE", "MI", "FA", "SOL", "LA"]

def _sintetizar_nota(freq: float, dur: float = 0.7) -> "pygame.Sound":
    sr = 44100
    t  = np.linspace(0, dur, int(sr * dur), endpoint=False)
    # síntese simples: seno + envelope leve
    onda = np.sin(2 * np.pi * freq * t) * 0.9
    # ataque/decay simples
    a = int(0.01 * sr)
    env = np.ones(len(t))
    env[:a] = np.linspace(0, 1, a)
    onda = onda * env
    onda16 = (onda * 0.9 * 32767).astype(np.int16)
    stereo = np.column_stack((onda16, onda16))
    return pygame.sndarray.make_sound(stereo)

SONS: dict = {}
if PYGAME_OK:
    # gerar apenas as notas usadas nos furos
    SONS = {n: _sintetizar_nota(NOTAS_FREQUENCIAS[n]) for n in FUROS_NOTAS if n in NOTAS_FREQUENCIAS}

# Placeholder para GIF quando a ocarina estiver toda tapada.
# Deixe a string vazia — você preencherá o caminho depois.
GIF_OCARINA_TODAS_CAMINHO = "john.gif"  # ex: 'sons/ocarina_todas.gif' (preencha depois)
# Captura/controle interno do GIF (cv2.VideoCapture) — inicializado sob demanda
_GIF_OCARINA_TODAS_CAP = None

# ──────────────────────────────── MediaPipe ────────────────────────────────────
try:
    import mediapipe as mp
    MP_OK  = True
    MP_API = "legacy" if hasattr(mp, "solutions") else "new"
except ImportError:
    MP_OK  = False
    MP_API = None

# ──────────────────────────────── Trimesh (3D mesh) ───────────────────────────
import trimesh

# ──────────────────────────────── ArUco ───────────────────────────────────────
_DICT   = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
_PARAMS = aruco.DetectorParameters()
_PARAMS.adaptiveThreshWinSizeMin    = 3
_PARAMS.adaptiveThreshWinSizeMax    = 23
_PARAMS.adaptiveThreshWinSizeStep   = 4
_PARAMS.minMarkerPerimeterRate      = 0.015
_PARAMS.maxMarkerPerimeterRate      = 4.5
_PARAMS.cornerRefinementMethod      = aruco.CORNER_REFINE_SUBPIX
DETECTOR = aruco.ArucoDetector(_DICT, _PARAMS)

ID_MET_A   = 0
ID_MET_B   = 1
ID_OCR_BASE = 2
ID_FURO_BASE = 3
TAMANHO_CM  = 6.7

# ──────────────────────────────── helpers ArUco ───────────────────────────────
def _detectar(frame) -> dict:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = DETECTOR.detectMarkers(gray)
    vistos = {}
    if ids is not None:
        for i, mid in enumerate(ids.flatten()):
            vistos[int(mid)] = corners[i]
    return vistos

def _centro(corners) -> tuple:
    c = corners[0][0]
    return int(c[:, 0].mean()), int(c[:, 1].mean())

def _lado_px(corners) -> float:
    c = corners[0]
    return float(np.mean([np.linalg.norm(c[i] - c[(i+1)%4]) for i in range(4)]))

def _label(img, texto, pos, escala=0.65, cor=(0,255,0), esp=2):
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX,
                escala, cor, esp, cv2.LINE_AA)

def _caixa_texto(img, texto, pos, escala=0.65, cor_txt=(0,255,0)):
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
    x, y = pos
    cv2.rectangle(img, (x-4, y-th-6), (x+tw+4, y+4), (0,0,0), -1)
    _label(img, texto, pos, escala, cor_txt)

# ══════════════════════════════════════════════════════════════════════════════
#  MODO METROLOGIA (aprimorado com histórico e gráfico)
# ══════════════════════════════════════════════════════════════════════════════
def modo_metrologia(cap: cv2.VideoCapture):
    print("\n[METROLOGIA] ID 0 e ID 1 | Q = sair\n")
    janela = "Metrologia ArUco"
    fps_t = time.time()
    fps_c = fps_val = 0

    while True:
        ok, frame = cap.read()
        if not ok: break
        vistos = _detectar(frame)

        # fps
        fps_c += 1
        agora = time.time()
        if agora - fps_t >= 1.0:
            fps_val = fps_c; fps_c = 0; fps_t = agora

        for mid in (ID_MET_A, ID_MET_B):
            if mid in vistos:
                aruco.drawDetectedMarkers(frame, [vistos[mid]], np.array([[mid]]))

        dist_cm = None
        if ID_MET_A in vistos and ID_MET_B in vistos:
            ca = _centro([vistos[ID_MET_A]])
            cb = _centro([vistos[ID_MET_B]])
            la = _lado_px(vistos[ID_MET_A])
            lb = _lado_px(vistos[ID_MET_B])
            ref = (la + lb) / 2.0
            dist_px   = math.dist(ca, cb)
            dist_borda = max(0.0, dist_px - la/2 - lb/2)
            dist_cm   = dist_borda * TAMANHO_CM / ref if ref else 0.0
            # linha e pontos
            cv2.line(frame, ca, cb, (0, 220, 255), 2, cv2.LINE_AA)
            for pt in (ca, cb):
                cv2.circle(frame, pt, 8, (0, 200, 255), -1)
                cv2.circle(frame, pt, 12, (0, 200, 255), 2)

            meio = ((ca[0]+cb[0])//2, (ca[1]+cb[1])//2 - 18)
            _caixa_texto(frame, f"{dist_cm:.1f} cm", meio, 0.95, (0,240,255))
        else:
            msg = ("Aponte o segundo marcador"
                   if (ID_MET_A in vistos or ID_MET_B in vistos)
                   else "Aponte os marcadores ID 0 e ID 1")
            _label(frame, msg, (12, 34), cor=(0,100,255))

        # histórico e gráfico removidos para ganho de performance

        _label(frame, f"FPS {fps_val}  |  METROLOGIA  |  Q = sair",
               (10, frame.shape[0]-10), 0.48, (160,160,160))
        cv2.imshow(janela, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cv2.destroyWindow(janela)

# ══════════════════════════════════════════════════════════════════════════════
#  OCARINA 3D — renderização volumétrica com OpenCV (sem dep. extra)
# ══════════════════════════════════════════════════════════════════════════════
_OCR_COOLDOWN = 0.30
_FURO_COR_LIVRE    = (120, 120, 120)
_FURO_COR_TAMPADO  = (0, 230, 110)
_FURO_COR_GLOW     = (60, 255, 160)

def _rot_y(ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def _rot_x(ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])


def _proj_point(v, cx, cy, focal):
    """Project 3D point `v` to 2D using simple pinhole model."""
    z = max(v[2], 0.001)
    return int(cx + focal * v[0] / z), int(cy - focal * v[1] / z)



def _gerar_mesh_ocarina():
    """
    Gera vértices de uma ocarina estilizada:
    corpo elipsoidal + bocal cilíndrico, em coords 3D normalizadas.
    Retorna (vertices, faces_com_cor).
    """
    verts = []
    faces = []

    # Corpo elipsoidal: raios (rx, ry, rz)
    rx, ry, rz = 1.8, 0.9, 0.85
    segs_u, segs_v = 16, 8
    for vi in range(segs_v + 1):
        phi = math.pi * vi / segs_v   # 0 .. pi
        for ui in range(segs_u):
            theta = 2*math.pi * ui / segs_u
            x = rx * math.sin(phi) * math.cos(theta) - 0.1
            y = ry * math.cos(phi)
            z = rz * math.sin(phi) * math.sin(theta)
            verts.append([x, y, z])

    # Faces do elipsoide
    for vi in range(segs_v):
        for ui in range(segs_u):
            a = vi*segs_u + ui
            b = vi*segs_u + (ui+1)%segs_u
            c = (vi+1)*segs_u + (ui+1)%segs_u
            d = (vi+1)*segs_u + ui
            # cor gradiente azul-roxo
            t  = vi / segs_v
            r  = int(60 + 100*t)
            g  = int(80 + 40*t)
            bl = int(180 - 60*t)
            faces.append(([a,b,c,d], (r, g, bl)))

    # Bocal: pequeno cilindro na ponta
    base_i = len(verts)
    boca_segs = 8
    boca_r    = 0.22
    for ci in range(boca_segs):
        ang = 2*math.pi * ci / boca_segs
        cx2 = boca_r * math.cos(ang)
        cz  = boca_r * math.sin(ang)
        verts.append([rx - 0.05, cx2, cz])        # base
        verts.append([rx + 0.55, cx2 * 0.6, cz * 0.6])  # ponta

    for ci in range(boca_segs):
        a = base_i + ci*2
        b = base_i + ci*2 + 1
        c = base_i + ((ci+1)%boca_segs)*2 + 1
        d = base_i + ((ci+1)%boca_segs)*2
        faces.append(([a,b,c,d], (200, 160, 80)))

    return np.array(verts, dtype=np.float64), faces

_OCR_VERTS, _OCR_FACES = _gerar_mesh_ocarina()

# Posições dos furos sobre a superfície do corpo
_FURO_POS_3D = [
    [-1.2,  0.55, 0.0],
    [-0.6,  0.70, 0.0],
    [ 0.0,  0.75, 0.0],
    [ 0.6,  0.70, 0.0],
    [ 1.1,  0.55, 0.0],
    [ 0.3, -0.60, 0.0],
]

def _desenhar_ocarina_3d(frame, cx, cy, escala, furos_estado, ang_y, ang_x, ondas):
    """Renderiza ocarina 3D volumétrica sobre o frame."""
    focal = escala * 3.2
    Ry = _rot_y(ang_y)
    Rx = _rot_x(ang_x)
    R  = Ry @ Rx

    # transformar vértices
    vr = (R @ (_OCR_VERTS * (escala/120.0)).T).T + np.array([0, 0, 3.5])

    pts2d = [_proj_point(v, cx, cy, focal) for v in vr]

    # z médio por face para painter's sort
    face_z = []
    for (idxs, cor) in _OCR_FACES:
        zm = np.mean([vr[i][2] for i in idxs])
        face_z.append((zm, idxs, cor))
    face_z.sort(key=lambda x: x[0])

    for zm, idxs, cor in face_z:
        poly = np.array([pts2d[i] for i in idxs], dtype=np.int32)
        # iluminação lambertiana simples
        if len(idxs) >= 3:
            v0 = vr[idxs[0]]; v1 = vr[idxs[1]]; v2 = vr[idxs[2]]
            n  = np.cross(v1-v0, v2-v0)
            nn = np.linalg.norm(n)
            if nn > 0:
                n /= nn
                luz = max(0.25, np.dot(n, np.array([0.5, 0.8, 0.3])))
            else:
                luz = 0.5
        else:
            luz = 0.7
        cor_l = tuple(int(c * luz) for c in cor)
        ov = frame.copy()
        cv2.fillPoly(ov, [poly], cor_l)
        cv2.addWeighted(ov, 0.78, frame, 0.22, 0, frame)
        cv2.polylines(frame, [poly], True, (15,15,15), 1, cv2.LINE_AA)

    # ─── furos 3D ───
    furo_verts = (R @ (np.array(_FURO_POS_3D, dtype=np.float64) * (escala/120.0)).T).T
    furo_verts += np.array([0, 0, 3.5])
    for i, fv in enumerate(furo_verts):
        fx, fy = _proj_point(fv, cx, cy, focal)
        tampado = furos_estado[i]
        raio = max(6, escala//9)

        # glow se tampado
        if tampado:
            for gr in range(raio+8, raio-1, -2):
                alpha = 0.06 if gr > raio else 0.35
                ov2 = frame.copy()
                cv2.circle(ov2, (fx, fy), gr, _FURO_COR_GLOW, -1)
                cv2.addWeighted(ov2, alpha, frame, 1-alpha, 0, frame)
            cv2.circle(frame, (fx, fy), raio, _FURO_COR_TAMPADO, -1)
        else:
            cv2.circle(frame, (fx, fy), raio, _FURO_COR_LIVRE, -1)
        cv2.circle(frame, (fx, fy), raio, (10,10,10), 1)
        # label nota
        nota = FUROS_NOTAS[i]
        _label(frame, nota, (fx-12, fy-raio-5), 0.35, (255,240,80), 1)

    # ─── ondas sonoras animadas ───
    for t_onda, cx_o, cy_o in ondas:
        prog = (time.time() - t_onda) / 0.8
        if prog < 1.0:
            r = int(prog * escala * 0.9)
            alp = int((1-prog) * 160)
            ov3 = frame.copy()
            cv2.circle(ov3, (cx_o, cy_o), r, (100,255,180), 2)
            cv2.addWeighted(ov3, 0.5, frame, 0.5, 0, frame)

def modo_ocarina(cap: cv2.VideoCapture):
    print("\n[OCARINA 3D] Base=ID2 | Furos=ID3-8 | Cubra para tocar | Q = sair\n")
    janela = "Ocarina 3D"
    cooldown: dict = {}
    ang_y = 0.0
    ang_x = 0.25
    ondas = []   # lista de (timestamp, cx, cy)
    furos_prev  = [False]*6
    acorde_buf  = []
    global _GIF_OCARINA_TODAS_CAP

    while True:
        ok, frame = cap.read()
        if not ok: break
        vistos = _detectar(frame)
        agora  = time.time()

        base_presente = ID_OCR_BASE in vistos
        if base_presente:
            bx, by  = _centro([vistos[ID_OCR_BASE]])
            escala  = max(45, int(_lado_px(vistos[ID_OCR_BASE]) * 1.1))
        else:
            bx, by, escala = frame.shape[1]//2, frame.shape[0]//2+40, 65

        furos_estado = []
        nota_ativa   = None
        for i in range(6):
            hid    = ID_FURO_BASE + i
            tampado = (hid not in vistos)
            furos_estado.append(tampado)

            if tampado and base_presente:
                nota = FUROS_NOTAS[i]
                if PYGAME_OK and (agora - cooldown.get(hid, 0)) > _OCR_COOLDOWN:
                    SONS[nota].play()
                    cooldown[hid] = agora
                    # onda
                    fv = np.array(_FURO_POS_3D[i], dtype=np.float64)
                    ondas.append((agora, bx, by))
                nota_ativa = nota

            if hid in vistos:
                aruco.drawDetectedMarkers(frame, [vistos[hid]], np.array([[hid]]))

        # limpar ondas antigas
        ondas = [(t,x,y) for t,x,y in ondas if agora-t < 0.85]

        # rotação contínua suave
        ang_y += 0.018
        ang_x  = 0.20 + 0.08*math.sin(agora)

        if base_presente:
            _desenhar_ocarina_3d(frame, bx, by, escala, furos_estado,
                                 ang_y, ang_x, ondas)
            _caixa_texto(frame, "OCARINA 3D", (bx-48, by-escala-18),
                         0.75, (255,210,50))

        # painel lateral de furos
        pn_x, pn_y = 10, 50
        for i in range(6):
            tampado = furos_estado[i] and base_presente
            cor = _FURO_COR_TAMPADO if tampado else _FURO_COR_LIVRE
            suf = " ●" if tampado else " ○"
            _label(frame, f"ID{ID_FURO_BASE+i} {FUROS_NOTAS[i]}{suf}",
                   (pn_x, pn_y + i*26), 0.48, cor, 1)

        # status
        if nota_ativa:
            st, cs = f"♪ {nota_ativa}", (0,255,100)
        elif base_presente:
            st, cs = "Cubra um furo para tocar", (200,200,50)
        else:
            st, cs = f"Aponte o marcador ID {ID_OCR_BASE}", (0,100,255)
        _label(frame, st, (12, 30), cor=cs)
        _label(frame, "OCARINA 3D  |  Q = sair",
               (10, frame.shape[0]-10), 0.48, (160,160,160))

        # Mostrar GIF especial somente quando TODOS os furos estiverem abertos (não tampados)
        try:
            todos_abertos = base_presente and all((not f) for f in furos_estado)
        except Exception:
            todos_abertos = False

        # Mostrar GIF somente se não houver som tocando
        sound_playing = False
        if PYGAME_OK:
            try:
                sound_playing = pygame.mixer.get_busy()
            except Exception:
                sound_playing = False

        if todos_abertos and GIF_OCARINA_TODAS_CAMINHO and not sound_playing:
            # inicializar capture do GIF sob demanda
            if _GIF_OCARINA_TODAS_CAP is None:
                if os.path.exists(GIF_OCARINA_TODAS_CAMINHO):
                    _GIF_OCARINA_TODAS_CAP = cv2.VideoCapture(GIF_OCARINA_TODAS_CAMINHO)
                    if not _GIF_OCARINA_TODAS_CAP.isOpened():
                        _GIF_OCARINA_TODAS_CAP.release(); _GIF_OCARINA_TODAS_CAP = None

            if _GIF_OCARINA_TODAS_CAP:
                ret, gf = _GIF_OCARINA_TODAS_CAP.read()
                if not ret:
                    # reinicia o GIF
                    _GIF_OCARINA_TODAS_CAP.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, gf = _GIF_OCARINA_TODAS_CAP.read()
                if ret and gf is not None:
                    # redimensionar GIF para encaixar próximo à ocarina
                    try:
                        gh = max(48, int(escala * 0.9))
                        gw = int(gf.shape[1] * (gh / gf.shape[0]))
                        gf2 = cv2.resize(gf, (gw, gh))
                        # posicionar acima da ocarina
                        x = min(frame.shape[1]-gw-10, bx + escala//2)
                        y = max(10, by - escala - gh - 6)
                        roi = frame[y:y+gh, x:x+gw]
                        if roi.shape[:2] == gf2.shape[:2]:
                            frame[y:y+gh, x:x+gw] = cv2.addWeighted(roi, 0.25, gf2, 0.75, 0)
                    except Exception:
                        pass
        cv2.imshow(janela, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cv2.destroyWindow(janela)

# ══════════════════════════════════════════════════════════════════════════════
#  MODO AR — cubo 3D sobre a mão 
# ══════════════════════════════════════════════════════════════════════════════
_HAND_CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
]

def _init_ar_model():
    """Inicializa o modelo AR usando Trimesh icosphere (fixo)."""
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    verts = np.array(mesh.vertices, dtype=np.float64)
    faces_raw = mesh.faces
    faces_cor = []
    for i, f in enumerate(faces_raw):
        n = mesh.face_normals[i] if hasattr(mesh, 'face_normals') else np.array([0,0,1])
        r = int(80  + 120 * abs(n[0]))
        g = int(120 + 80  * abs(n[1]))
        b = int(180 + 60  * abs(n[2]))
        faces_cor.append((list(f), (r, g, b)))
    faces_cor = faces_cor[:300]
    print("[AR] Usando Trimesh (icosphere) ✓")
    return verts, faces_cor

_AR_VERTS, _AR_FACES = _init_ar_model()

def _renderizar_objeto_3d(frame, cx, cy, tamanho, ang_y, ang_x):
    """
    Renderiza modelo 3D com iluminação lambertiana, painter's sort e
    oclusão opcional (apaga partes sob os landmarks da mão).
    """
    focal = tamanho * 5.0
    Ry = _rot_y(ang_y)
    Rx = _rot_x(ang_x)
    R  = Ry @ Rx
    scale = tamanho * 0.012

    vr = (R @ (_AR_VERTS * scale).T).T
    vr[:, 2] += 3.8   # afastar da câmera

    pts2d = [_proj_point(v, cx, cy, focal) for v in vr]

    # z médio por face
    face_data = []
    for (idxs, cor) in _AR_FACES:
        if len(idxs) < 3: continue
        zm = np.mean([vr[i][2] for i in idxs])
        face_data.append((zm, idxs, cor))
    face_data.sort(key=lambda x: x[0])

    luz_dir = np.array([0.4, 0.7, 0.4])
    luz_dir /= np.linalg.norm(luz_dir)

    for zm, idxs, cor in face_data:
        poly = np.array([pts2d[i] for i in idxs], dtype=np.int32)
        # normal da face para iluminação
        if len(idxs) >= 3:
            v0 = vr[idxs[0]]; v1 = vr[idxs[1]]; v2 = vr[idxs[2]]
            n  = np.cross(v1-v0, v2-v0)
            nn = np.linalg.norm(n)
            if nn > 0: n /= nn
            difuso  = max(0.0, np.dot(n, luz_dir))
            # especular Blinn-Phong
            h_vec = luz_dir + np.array([0,0,-1])
            h_vec /= max(np.linalg.norm(h_vec), 1e-6)
            spec   = max(0.0, np.dot(n, h_vec))**24
            luz    = 0.25 + 0.60*difuso + 0.15*spec
        else:
            luz = 0.6
        cor_l = tuple(min(255, int(c*luz)) for c in cor)
        cv2.fillPoly(frame, [poly], cor_l)
        cv2.polylines(frame, [poly], True, (10,10,10), 1)

    # sombra elíptica no centro da palma
    sh = frame.copy()
    cv2.ellipse(sh, (cx, cy + tamanho + 8),
                (max(5, tamanho//2), max(3, tamanho//5)),
                0, 0, 360, (0,0,0), -1)
    cv2.addWeighted(sh, 0.25, frame, 0.75, 0, frame)

    # (oclusão por landmarks removida para performance)

def _landmarks_to_pts(lms, w, h):
    return [(int(l.x*w), int(l.y*h)) for l in (lms.landmark if hasattr(lms,'landmark') else lms)]

def modo_ar_mediapipe(cap: cv2.VideoCapture):
    if not MP_OK:
        messagebox.showerror("MediaPipe", "MediaPipe não instalado.\npip install mediapipe")
        return

    print("\n[AR] Modelo: Trimesh icosphere | Q = sair\n")
    janela  = "Realidade Aumentada 3D"
    ang_y   = 0.0
    ang_x   = 0.0
    tam_alvo = 50
    tam_atual = 50.0
    PALMA_IDS = [0, 5, 9, 13, 17]
    fps_t = time.time()
    fps_c = 0
    fps_val = 0

    if MP_API == "legacy":
        hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.72,
            min_tracking_confidence=0.65,
        )

        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1)
            fps_c += 1
            agora = time.time()
            if agora - fps_t >= 1.0:
                fps_val = fps_c
                fps_c = 0
                fps_t = agora
            h, w  = frame.shape[:2]
            res   = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if res.multi_hand_landmarks:
                for lms in res.multi_hand_landmarks:
                    pts = _landmarks_to_pts(lms, w, h)
                    # processa e renderiza (agora centralizado)
                    for a, b in _HAND_CONN:
                        cv2.line(frame, pts[a], pts[b], (60,200,60), 2)
                    for pt in pts:
                        cv2.circle(frame, pt, 4, (0,255,0), -1)
                    cx = int(np.mean([pts[i][0] for i in PALMA_IDS]))
                    cy = int(np.mean([pts[i][1] for i in PALMA_IDS]))
                    comp = math.dist(pts[0], pts[9])
                    tam_alvo = max(18, int(comp * 0.22))
                    tam_atual = tam_atual * 0.75 + tam_alvo * 0.25
                    ang_y += 0.04
                    ang_x  = 0.30 * math.sin(time.time() * 0.7)
                    obj_y = int(cy) - int(tam_atual * 0.2)
                    _renderizar_objeto_3d(frame, cx, obj_y, int(tam_atual), ang_y, ang_x)
            else:
                _label(frame, "Mostre a mao aberta",
                       (12, 40), cor=(0,100,255))
                ang_y += 0.012

            _label(frame, f"FPS {fps_val}  |  AR 3D  |  Trimesh  |  Q = sair",
                 (10, frame.shape[0]-10), 0.48, (160,160,160))
            cv2.imshow(janela, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        hands.close()

    else:
        import urllib.request
        model_path = "hand_landmarker.task"
        if not os.path.exists(model_path):
            print("  Baixando modelo (~9 MB)…")
            try:
                urllib.request.urlretrieve(
                    "https://storage.googleapis.com/mediapipe-models/"
                    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                    model_path)
            except Exception as e:
                print(f"  [ERRO] {e}"); return

        from mediapipe.tasks import python as _mpt
        from mediapipe.tasks.python import vision as _mpv
        detector = _mpv.HandLandmarker.create_from_options(
            _mpv.HandLandmarkerOptions(
                base_options=_mpt.BaseOptions(model_asset_path=model_path),
                running_mode=_mpv.RunningMode.IMAGE,
                num_hands=1,
            ))

        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1)
            fps_c += 1
            agora = time.time()
            if agora - fps_t >= 1.0:
                fps_val = fps_c
                fps_c = 0
                fps_t = agora
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res   = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

            if res.hand_landmarks:
                for lms in res.hand_landmarks:
                    pts = [(int(l.x*w), int(l.y*h)) for l in lms]
                    for a, b in _HAND_CONN:
                        cv2.line(frame, pts[a], pts[b], (60,200,60), 2)
                    for pt in pts:
                        cv2.circle(frame, pt, 4, (0,255,0), -1)
                    cx = int(np.mean([pts[i][0] for i in PALMA_IDS]))
                    cy = int(np.mean([pts[i][1] for i in PALMA_IDS]))
                    comp = math.dist(pts[0], pts[9])
                    tam_alvo = max(18, int(comp * 0.22))
                    tam_atual = tam_atual * 0.75 + tam_alvo * 0.25
                    ang_y += 0.04
                    ang_x  = 0.30 * math.sin(time.time() * 0.7)
                    obj_y = int(cy) - int(tam_atual * 0.2)
                    _renderizar_objeto_3d(frame, cx, obj_y, int(tam_atual), ang_y, ang_x)
            else:
                _label(frame, "Mostre a mao aberta",
                       (12, 40), cor=(0,100,255))
                ang_y += 0.012

                _label(frame, f"FPS {fps_val}  |  AR 3D  |  Trimesh  |  Q = sair",
                                     (10, frame.shape[0]-10), 0.48, (160,160,160))
            cv2.imshow(janela, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        detector.close()

    cv2.destroyWindow(janela)


# ══════════════════════════════════════════════════════════════════════════════
#  CÂMERA
# ══════════════════════════════════════════════════════════════════════════════
def _abrir_camera() -> "cv2.VideoCapture | None":
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print(f"Câmera aberta (índice {idx})")
            return cap
        cap.release()
    return None

# ══════════════════════════════════════════════════════════════════════════════
#  INTERFACE GRÁFICA
# ══════════════════════════════════════════════════════════════════════════════
_DARK   = "#0b0e15"
_CARD   = "#141921"
_CARD2  = "#1a2030"
_ACCENT = "#3b82f6"
_ACCENT2= "#22d3ee"
_PURPLE = "#a855f7"
_GREEN  = "#22c55e"
_AMBER  = "#f59e0b"
_TEXT   = "#e2e8f0"
_MUTED  = "#64748b"

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Visão Computacional Avançada")
        self.resizable(False, False)
        self.configure(bg=_DARK)
        self.cap: "cv2.VideoCapture | None" = None
        self._status_var = tk.StringVar(value="Câmera não iniciada")
        self._anim_idx  = 0
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._fechar)
        # cabeçalho estático (animação removida para simplicidade)

    def _build_ui(self):
        # ── header ──────────────────────────────────────────────────────────
        header = tk.Frame(self, bg=_CARD, pady=20)
        header.pack(fill="x")
        self._titulo = tk.Label(header,
            text="⬡  VISÃO COMPUTACIONAL  ⬡",
            font=("Courier New", 18, "bold"),
            bg=_CARD, fg=_ACCENT2)
        self._titulo.pack()
        tk.Label(header,
            text="Metrologia  ·  Ocarina 3D  ·  Realidade Aumentada",
            font=("Courier New", 9),
            bg=_CARD, fg=_MUTED).pack(pady=(2,0))

        # linha separadora
        tk.Frame(self, bg=_ACCENT, height=2).pack(fill="x")

        # ── câmera ──────────────────────────────────────────────────────────
        sec_cam = tk.LabelFrame(self, text=" ◈ Câmera ",
            font=("Courier New",10,"bold"), bg=_DARK, fg=_MUTED,
            bd=1, relief="groove", labelanchor="nw")
        sec_cam.pack(fill="x", padx=18, pady=(14,0))

        self._cam_lbl = tk.Label(sec_cam, textvariable=self._status_var,
            font=("Courier New",10), bg=_DARK, fg=_MUTED)
        self._cam_lbl.pack(side="left", padx=16, pady=10)

        self._btn_cam = self._botao(sec_cam,"▶  Iniciar câmera",
            self._iniciar_camera, _ACCENT)
        self._btn_cam.pack(side="right", padx=16, pady=10)

        # ── modos ────────────────────────────────────────────────────────────
        sec_m = tk.LabelFrame(self, text=" ◈ Modos ",
            font=("Courier New",10,"bold"), bg=_DARK, fg=_MUTED,
            bd=1, relief="groove", labelanchor="nw")
        sec_m.pack(fill="both", expand=True, padx=18, pady=12)

        modos = [
            ("1 Metrologia", "Distância (cm)", self._run_metrologia, _ACCENT, "📏"),
            ("2 Ocarina",   "Ocarina 3D",       self._run_ocarina,   _PURPLE, "🎵"),
            ("3 AR",        "Realidade Aumentada", self._run_ar,      _GREEN,  "🖐"),
        ]
        for titulo, desc, cmd, cor, ico in modos:
            card = tk.Frame(sec_m, bg=_CARD2, padx=14, pady=11)
            card.pack(fill="x", pady=5, padx=6)
            # ícone
            tk.Label(card, text=ico, font=("Segoe UI Emoji",22),
                     bg=_CARD2, fg=cor).pack(side="left", padx=(0,10))
            left = tk.Frame(card, bg=_CARD2)
            left.pack(side="left", fill="both", expand=True)
            tk.Label(left, text=titulo,
                     font=("Courier New",11,"bold"),
                     bg=_CARD2, fg=_TEXT, anchor="w").pack(anchor="w")
            tk.Label(left, text=desc,
                     font=("Courier New",8),
                     bg=_CARD2, fg=_MUTED, anchor="w",
                     wraplength=340, justify="left").pack(anchor="w")
            self._botao(card, "Executar ▶", cmd, cor).pack(
                side="right", padx=(10,0))

        # barra de status simplificada
        bar = tk.Frame(self, bg=_CARD, pady=8)
        bar.pack(fill="x", side="bottom")
        tk.Label(bar, text="Ready", font=("Courier New",9), bg=_CARD, fg=_MUTED).pack()

    # método de animação do cabeçalho removido (simplificação)

    def _botao(self, parent, texto, cmd, cor=_ACCENT):
        btn = tk.Button(parent, text=texto, command=cmd,
            font=("Courier New",10,"bold"),
            bg=cor, fg="white", activebackground=cor,
            relief="flat", padx=14, pady=7, cursor="hand2")
        claro = self._clarear(cor, 35)
        btn.bind("<Enter>", lambda e: btn.configure(bg=claro))
        btn.bind("<Leave>", lambda e: btn.configure(bg=cor))
        return btn

    @staticmethod
    def _clarear(hex_color: str, f=30) -> str:
        r = min(255, int(hex_color[1:3],16)+f)
        g = min(255, int(hex_color[3:5],16)+f)
        b = min(255, int(hex_color[5:7],16)+f)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _iniciar_camera(self):
        if self.cap and self.cap.isOpened():
            messagebox.showinfo("Câmera","Câmera já está ativa."); return
        self.cap = _abrir_camera()
        if self.cap:
            self._status_var.set("✓  Câmera ativa")
            self._cam_lbl.configure(fg=_GREEN)
            self._btn_cam.configure(text="Câmera ativa  ✓", state="disabled")
        else:
            messagebox.showerror("Câmera","Não foi possível abrir a câmera.")

    def _verificar_cam(self) -> bool:
        if self.cap and self.cap.isOpened(): return True
        messagebox.showwarning("Câmera","Inicie a câmera primeiro.")
        return False

    def _run_metrologia(self):
        if self._verificar_cam():
            self.withdraw(); modo_metrologia(self.cap); self.deiconify()

    def _run_ocarina(self):
        if self._verificar_cam():
            self.withdraw(); modo_ocarina(self.cap); self.deiconify()

    def _run_ar(self):
        if self._verificar_cam():
            self.withdraw(); modo_ar_mediapipe(self.cap); self.deiconify()


    def _fechar(self):
        if self.cap: self.cap.release()
        cv2.destroyAllWindows()
        self.destroy()

def main():
    app = App()
    app.mainloop()

if __name__ == "__main__":
    main()