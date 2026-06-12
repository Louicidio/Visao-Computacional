"""
3o Trabalho Pratico - Visao Computacional
Analise de raizes vegetais (b0207 e b0309)

Autor: [Seu Nome]
Data: 2026
"""

import sys
import os
import glob
import numpy as np
import pyvista as pv
from PIL import Image
from scipy import ndimage
from skimage import morphology, filters, measure
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from datetime import datetime

# Constantes de configuracao
BORDER_PX = 10
GAUSSIAN_SIGMA = 1.5
SMOOTH_ITER = 50
DECIMATE_RATIO = 0.5
SCREENSHOT_DIR = "screenshots"


class VolumeProcessor:
    """Processador de volumes 3D a partir de sequencias de imagens."""

    def __init__(self, name):
        self.name = name
        self.volume_raw = None
        self.volume = None
        self.binary = None
        self.spacing = (1.0, 1.0, 1.0)
        self.threshold_value = None

    def load(self, folder_path):
        """Carrega imagens de uma pasta e monta volume 3D."""
        patterns = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp']
        files = []
        for pattern in patterns:
            files.extend(glob.glob(os.path.join(folder_path, pattern)))

        if not files:
            raise FileNotFoundError(f"Nenhuma imagem encontrada em {folder_path}")

        files = sorted(files)
        slices = []
        for f in files:
            img = Image.open(f).convert('L')
            slices.append(np.array(img, dtype=np.uint8))

        self.volume_raw = np.stack(slices, axis=0)
        self.volume = self.volume_raw.copy()
        return len(files)

    def preprocess(self):
        """Pre-processamento: bordas -> gaussiano -> otsu -> binario."""
        vol = self.volume_raw.copy()

        # Remocao de bordas externas
        if BORDER_PX > 0:
            h, w = vol.shape[1], vol.shape[2]
            if BORDER_PX < h // 2 and BORDER_PX < w // 2:
                vol = vol[:, BORDER_PX:h - BORDER_PX, BORDER_PX:w - BORDER_PX]

        # Filtro Gaussiano para reducao de ruido
        vol = ndimage.gaussian_filter(vol, sigma=GAUSSIAN_SIGMA)

        # Threshold automatico de Otsu
        self.threshold_value = filters.threshold_otsu(vol)
        self.binary = (vol > self.threshold_value).astype(np.uint8)

        # Encontrar bounding box da regiao de interesse
        coords = np.argwhere(self.binary > 0)
        if len(coords) > 0:
            zmin, ymin, xmin = coords.min(axis=0)
            zmax, ymax, xmax = coords.max(axis=0) + 1
            margin = 2
            zmin = max(0, zmin - margin)
            ymin = max(0, ymin - margin)
            xmin = max(0, xmin - margin)
            zmax = min(vol.shape[0], zmax + margin)
            ymax = min(vol.shape[1], ymax + margin)
            xmax = min(vol.shape[2], xmax + margin)
            vol = vol[zmin:zmax, ymin:ymax, xmin:xmax]
            self.binary = self.binary[zmin:zmax, ymin:ymax, xmin:xmax]

        self.volume = vol
        return self.volume.shape

    def to_imagedata(self):
        """Converte volume numpy para pyvista.ImageData."""
        grid = pv.ImageData()
        nz, ny, nx = self.volume.shape
        grid.dimensions = (nx, ny, nz)
        grid.spacing = self.spacing
        grid.point_data["values"] = self.volume.flatten(order='C').astype(np.float32)
        return grid

    def generate_isosurface(self):
        """Gera isosuperficie usando Marching Cubes."""
        grid = self.to_imagedata()
        iso = grid.contour(isosurfaces=[float(self.threshold_value)], scalars="values")
        return iso

    def smooth_mesh(self, mesh):
        """Aplica suavizacao Taubin/Laplacian na malha."""
        if mesh.n_points > 0:
            return mesh.smooth(n_iter=SMOOTH_ITER, relaxation_factor=0.1)
        return mesh

    def decimate_mesh(self, mesh, ratio=DECIMATE_RATIO):
        """Aplica decimacao (reducao de poligonos) na malha."""
        if 0 < ratio < 1 and mesh.n_points > 0:
            return mesh.decimate(ratio)
        return mesh

    def generate_skeleton(self):
        """Gera esqueleto 3D usando skeletonize."""
        return morphology.skeletonize(self.binary > 0)

    def compute_skeleton_depth(self):
        """Calcula profundidade maxima do esqueleto usando BFS."""
        skel = self.generate_skeleton()
        skel_points = np.argwhere(skel)

        if len(skel_points) == 0:
            return 0, 0, 0, 0, 0, 0

        # Construir grafo de adjacencia 26-conectado
        kernel = np.ones((3, 3, 3), dtype=int)
        kernel[1, 1, 1] = 0
        neighbors = ndimage.convolve(skel.astype(int), kernel, mode='constant', cval=0)
        neighbor_count = neighbors[skel > 0]

        # Identificar endpoints (grau 1) e branch points (grau >= 3)
        endpoints = int(np.sum(neighbor_count == 1))
        branch_points = int(np.sum(neighbor_count >= 3))
        regular_points = int(np.sum(neighbor_count == 2))
        total_nodes = len(skel_points)

        # Calcular profundidade maxima (BFS simples)
        # Usar distancia euclidiana do ponto mais baixo (raiz) ate cada endpoint
        if len(skel_points) > 0:
            # Ponto raiz: menor coordenada Z (base da raiz)
            root_idx = np.argmin(skel_points[:, 0])
            root = skel_points[root_idx]

            # Calcular distancias de todos os pontos ao root
            distances = np.linalg.norm(skel_points - root, axis=1)
            max_depth = float(np.max(distances))
        else:
            max_depth = 0

        # Comprimento medio dos ramos
        n_branches = max(1, endpoints + branch_points - 1)
        avg_branch_length = float(total_nodes / n_branches)

        return total_nodes, endpoints, branch_points, max_depth, avg_branch_length, regular_points

    def compute_metrics(self):
        """Calcula todas as metricas geometricas e do esqueleto."""
        metrics = {}

        # Volume
        voxel_count = int(np.sum(self.binary))
        metrics['volume_voxels'] = voxel_count
        metrics['volume_mm3'] = float(voxel_count * np.prod(self.spacing))

        # Area superficial
        iso = self.generate_isosurface()
        iso_smooth = self.smooth_mesh(iso)
        iso_dec = self.decimate_mesh(iso_smooth)
        metrics['surface_area'] = float(iso_dec.area) if iso_dec.n_points > 0 else 0.0
        metrics['faces_before'] = iso.n_faces
        metrics['faces_after'] = iso_dec.n_faces

        # Compacidade
        V = metrics['volume_mm3']
        A = metrics['surface_area']
        metrics['compactness'] = float(36 * np.pi * V ** 2 / A ** 3) if A > 0 else 0.0

        # Excentricidade (PCA)
        coords = np.argwhere(self.binary > 0).astype(float)
        if len(coords) > 10:
            center = coords.mean(axis=0)
            centered = coords - center
            inertia = centered.T @ centered / len(coords)
            eigenvalues = np.sort(np.linalg.eigvalsh(inertia))[::-1]
            metrics['eccentricity'] = float(
                np.sqrt(1 - eigenvalues[2] / eigenvalues[0])
            ) if eigenvalues[0] > 0 else 0.0
        else:
            metrics['eccentricity'] = 0.0

        # Metricas do esqueleto
        total_nodes, endpoints, branch_points, max_depth, avg_branch_length, regular_points = \
            self.compute_skeleton_depth()

        metrics['skeleton_total_nodes'] = total_nodes
        metrics['skeleton_endpoints'] = endpoints
        metrics['skeleton_branch_points'] = branch_points
        metrics['skeleton_regular_points'] = regular_points
        metrics['skeleton_max_depth'] = max_depth
        metrics['skeleton_avg_branch_length'] = avg_branch_length
        metrics['skeleton_num_branches'] = max(1, endpoints + branch_points - 1)

        return metrics


class PDFReport:
    """Gerador de relatorio PDF."""

    def __init__(self, filename="relatorio.pdf"):
        self.filename = filename
        self.c = canvas.Canvas(filename, pagesize=A4)
        self.width, self.height = A4

    def generate(self, processors, metrics_dict):
        """Gera o relatorio completo."""
        self._add_title()
        self._add_preprocessing_section()
        self._add_screenshots_section()
        self._add_metrics_table(metrics_dict)
        self._add_comparison_section(metrics_dict)
        self.c.save()
        return self.filename

    def _add_title(self):
        """Adiciona pagina de titulo."""
        self.c.setFont("Helvetica-Bold", 24)
        self.c.drawCentredString(self.width / 2, self.height - 3 * cm,
                                 "Relatorio de Analise de Raizes")
        self.c.setFont("Helvetica", 12)
        self.c.drawCentredString(self.width / 2, self.height - 4 * cm,
                                 f"Data: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
        self.c.showPage()

    def _add_preprocessing_section(self):
        """Adiciona secao de descricao do pre-processamento."""
        self.c.setFont("Helvetica-Bold", 16)
        self.c.drawString(2 * cm, self.height - 2 * cm, "1. Pre-processamento")

        self.c.setFont("Helvetica", 10)
        y = self.height - 3 * cm
        text = [
            "O pre-processamento inclui as seguintes etapas:",
            "",
            "1. Remocao de bordas externas (10 pixels)",
            "2. Aplicacao de filtro Gaussiano (sigma=1.5) para reducao de ruido",
            "3. Segmentacao automatica usando threshold de Otsu",
            "4. Geracao de volume binario (fundo=0, raiz=1)",
            "5. Recorte para bounding box da regiao de interesse"
        ]

        for line in text:
            self.c.drawString(2 * cm, y, line)
            y -= 0.5 * cm

        self.c.showPage()

    def _add_screenshots_section(self):
        """Adiciona secao de capturas de tela."""
        self.c.setFont("Helvetica-Bold", 16)
        self.c.drawString(2 * cm, self.height - 2 * cm, "2. Visualizacoes")

        y = self.height - 3 * cm
        screenshot_files = [
            ("DVR", "dvr_b0207.png"),
            ("Isosuperficie", "iso_b0207.png"),
            ("Esqueleto + Iso", "skel_b0207.png"),
            ("Janela Sincronizada", "sync_b0207.png")
        ]

        for title, filename in screenshot_files:
            filepath = os.path.join(SCREENSHOT_DIR, filename)
            if os.path.exists(filepath):
                self.c.setFont("Helvetica-Bold", 12)
                self.c.drawString(2 * cm, y, title)
                y -= 0.5 * cm

                try:
                    self.c.drawImage(filepath, 3 * cm, y - 10 * cm,
                                     width=14 * cm, height=10 * cm, preserveAspectRatio=True)
                    y -= 11 * cm
                except:
                    self.c.drawString(3 * cm, y, f"[Imagem nao disponivel: {filename}]")
                    y -= 1 * cm

                if y < 5 * cm:
                    self.c.showPage()
                    y = self.height - 2 * cm

        self.c.showPage()

    def _add_metrics_table(self, metrics_dict):
        """Adiciona tabela de metricas."""
        self.c.setFont("Helvetica-Bold", 16)
        self.c.drawString(2 * cm, self.height - 2 * cm, "3. Metricas")

        y = self.height - 3 * cm
        self.c.setFont("Helvetica-Bold", 10)
        self.c.drawString(2 * cm, y, "Metrica")
        self.c.drawString(8 * cm, y, "b0207")
        self.c.drawString(12 * cm, y, "b0309")
        y -= 0.5 * cm

        self.c.setFont("Helvetica", 9)
        metrics_to_show = [
            ("Volume (voxels)", "volume_voxels", False),
            ("Volume (mm3)", "volume_mm3", True),
            ("Area superficial", "surface_area", True),
            ("Compacidade", "compactness", True),
            ("Excentricidade", "eccentricity", True),
            ("Nos do esqueleto", "skeleton_total_nodes", False),
            ("Endpoints", "skeleton_endpoints", False),
            ("Pontos de ramificacao", "skeleton_branch_points", False),
            ("Profundidade maxima", "skeleton_max_depth", True),
            ("Comprimento medio ramos", "skeleton_avg_branch_length", True),
        ]

        for label, key, is_float in metrics_to_show:
            self.c.drawString(2 * cm, y, label)

            if "b0207" in metrics_dict and key in metrics_dict["b0207"]:
                val = metrics_dict["b0207"][key]
                text = f"{val:.2f}" if is_float else str(val)
                self.c.drawString(8 * cm, y, text)

            if "b0309" in metrics_dict and key in metrics_dict["b0309"]:
                val = metrics_dict["b0309"][key]
                text = f"{val:.2f}" if is_float else str(val)
                self.c.drawString(12 * cm, y, text)

            y -= 0.4 * cm

        self.c.showPage()

    def _add_comparison_section(self, metrics_dict):
        """Adiciona secao de discussao comparativa."""
        self.c.setFont("Helvetica-Bold", 16)
        self.c.drawString(2 * cm, self.height - 2 * cm, "4. Discussao")

        y = self.height - 3 * cm
        self.c.setFont("Helvetica", 10)

        if "b0207" in metrics_dict and "b0309" in metrics_dict:
            m1 = metrics_dict["b0207"]
            m2 = metrics_dict["b0309"]

            comparisons = []

            # Volume
            if m1['volume_mm3'] > m2['volume_mm3']:
                bigger, smaller = "b0207", "b0309"
            else:
                bigger, smaller = "b0309", "b0207"
            comparisons.append(
                f"A raiz {bigger} apresenta maior volume ({m1['volume_mm3']:.0f} vs "
                f"{m2['volume_mm3']:.0f} voxels)."
            )

            # Compacidade
            if m1['compactness'] > m2['compactness']:
                comparisons.append(
                    f"A raiz b0207 e mais compacta (mais esferica)."
                )
            else:
                comparisons.append(
                    f"A raiz b0309 e mais compacta (mais esferica)."
                )

            # Excentricidade
            if m1['eccentricity'] > m2['eccentricity']:
                comparisons.append(
                    f"A raiz b0207 e mais alongada (maior excentricidade)."
                )
            else:
                comparisons.append(
                    f"A raiz b0309 e mais alongada (maior excentricidade)."
                )

            # Complexidade esqueletica
            if m1['skeleton_total_nodes'] > m2['skeleton_total_nodes']:
                comparisons.append(
                    f"A raiz b0207 possui maior complexidade esqueletica "
                    f"({m1['skeleton_total_nodes']} vs {m2['skeleton_total_nodes']} nos)."
                )
            else:
                comparisons.append(
                    f"A raiz b0309 possui maior complexidade esqueletica "
                    f"({m2['skeleton_total_nodes']} vs {m1['skeleton_total_nodes']} nos)."
                )

            for comp in comparisons:
                self.c.drawString(2 * cm, y, comp)
                y -= 0.5 * cm
                if y < 3 * cm:
                    self.c.showPage()
                    y = self.height - 2 * cm

        self.c.showPage()


def capture_screenshot(plotter, filename):
    """Captura screenshot de uma janela PyVista."""
    if not os.path.exists(SCREENSHOT_DIR):
        os.makedirs(SCREENSHOT_DIR)
    filepath = os.path.join(SCREENSHOT_DIR, filename)
    plotter.screenshot(filepath)
    return filepath


def select_root(processors):
    """Seleciona qual raiz operar."""
    print("\nEscolha uma raiz:")
    print("  1 - b0207")
    print("  2 - b0309")
    choice = input("> ").strip()
    if choice == "1":
        return "b0207"
    elif choice == "2":
        return "b0309"
    else:
        print("Opcao invalida!")
        return None


def show_dvr(processors):
    """Gera visualizacao DVR."""
    name = select_root(processors)
    if not name or name not in processors:
        return

    proc = processors[name]
    grid = proc.to_imagedata()
    pl = pv.Plotter(title=f"DVR - {name}")
    pl.add_volume(grid, scalars="values", opacity="linear", shade=False, cmap="viridis")
    pl.add_text(f"DVR - {name}", font_size=12)
    pl.show(auto_close=False)
    capture_screenshot(pl, f"dvr_{name}.png")
    pl.close()


def show_isosurface(processors):
    """Gera isosuperficie original."""
    name = select_root(processors)
    if not name or name not in processors:
        return

    proc = processors[name]
    iso = proc.generate_isosurface()
    pl = pv.Plotter(title=f"Isosuperficie - {name}")
    pl.add_mesh(iso, color="tan", smooth_shading=True, show_edges=False)
    pl.add_text(f"Isosuperficie - {name}\n{iso.n_points} pontos, {iso.n_faces} faces",
                font_size=12)
    pl.show(auto_close=False)
    capture_screenshot(pl, f"iso_{name}.png")
    pl.close()


def apply_smoothing(processors):
    """Aplica suavizacao na isosuperficie."""
    name = select_root(processors)
    if not name or name not in processors:
        return

    proc = processors[name]
    iso = proc.generate_isosurface()
    iso_smooth = proc.smooth_mesh(iso)

    pl = pv.Plotter(title=f"Suavizacao - {name}", shape=(1, 2))
    pl.subplot(0, 0)
    pl.add_text("Original", font_size=12)
    pl.add_mesh(iso, color="tan", smooth_shading=True)
    pl.subplot(0, 1)
    pl.add_text("Suavizada", font_size=12)
    pl.add_mesh(iso_smooth, color="tan", smooth_shading=True)
    pl.link_views()
    pl.show(auto_close=False)
    capture_screenshot(pl, f"smooth_{name}.png")
    pl.close()

    print(f"\nSuavizacao aplicada: {SMOOTH_ITER} iteracoes")


def apply_decimation(processors):
    """Aplica decimacao na isosuperficie."""
    name = select_root(processors)
    if not name or name not in processors:
        return

    proc = processors[name]
    iso = proc.generate_isosurface()
    iso_smooth = proc.smooth_mesh(iso)
    iso_dec = proc.decimate_mesh(iso_smooth)

    faces_before = iso.n_faces
    faces_after = iso_dec.n_faces
    reduction = (1 - faces_after / faces_before) * 100

    pl = pv.Plotter(title=f"Decimacao - {name}", shape=(1, 2))
    pl.subplot(0, 0)
    pl.add_text(f"Antes: {faces_before} faces", font_size=12)
    pl.add_mesh(iso_smooth, color="tan", smooth_shading=True)
    pl.subplot(0, 1)
    pl.add_text(f"Depois: {faces_after} faces", font_size=12)
    pl.add_mesh(iso_dec, color="tan", smooth_shading=True)
    pl.link_views()
    pl.show(auto_close=False)
    capture_screenshot(pl, f"decimate_{name}.png")
    pl.close()

    print(f"\nDecimacao aplicada:")
    print(f"  Antes: {faces_before} faces")
    print(f"  Depois: {faces_after} faces")
    print(f"  Reducao: {reduction:.1f}%")


def show_skeleton(processors):
    """Gera esqueleto 3D."""
    name = select_root(processors)
    if not name or name not in processors:
        return

    proc = processors[name]
    skel = proc.generate_skeleton()
    skel_points = np.argwhere(skel).astype(float)

    pl = pv.Plotter(title=f"Esqueleto - {name}")
    if len(skel_points) > 0:
        cloud = pv.PolyData(skel_points)
        pl.add_mesh(cloud, color="blue", point_size=2, render_points_as_spheres=True)
    pl.add_text(f"Esqueleto - {name}\n{len(skel_points)} pontos", font_size=12)
    pl.show(auto_close=False)
    capture_screenshot(pl, f"skel_{name}.png")
    pl.close()


def show_skeleton_combined(processors):
    """Visualiza isosuperficie + esqueleto combinados."""
    name = select_root(processors)
    if not name or name not in processors:
        return

    proc = processors[name]
    iso = proc.generate_isosurface()
    iso_smooth = proc.smooth_mesh(iso)
    iso_dec = proc.decimate_mesh(iso_smooth)

    skel = proc.generate_skeleton()
    skel_points = np.argwhere(skel).astype(float)

    pl = pv.Plotter(title=f"Isosuperficie + Esqueleto - {name}")
    pl.add_mesh(iso_dec, color="tan", opacity=0.3, smooth_shading=True)
    if len(skel_points) > 0:
        cloud = pv.PolyData(skel_points)
        pl.add_mesh(cloud, color="blue", point_size=2, render_points_as_spheres=True)
    pl.add_text(f"Isosuperficie + Esqueleto - {name}", font_size=12)
    pl.show(auto_close=False)
    capture_screenshot(pl, f"skel_combined_{name}.png")
    pl.close()


def compute_metrics(processors):
    """Calcula e exibe metricas."""
    name = select_root(processors)
    if not name or name not in processors:
        return

    proc = processors[name]
    print(f"\nCalculando metricas para {name}...")
    m = proc.compute_metrics()

    print(f"\n=== Metricas: {name} ===")
    print(f"Volume (voxels):              {m['volume_voxels']}")
    print(f"Volume (mm3):                 {m['volume_mm3']:.2f}")
    print(f"Area de Superficie:           {m['surface_area']:.2f}")
    print(f"  Faces antes:                {m['faces_before']}")
    print(f"  Faces depois:               {m['faces_after']}")
    print(f"Compacidade (36pi*V^2/A^3):   {m['compactness']:.4f}")
    print(f"Excentricidade:               {m['eccentricity']:.4f}")
    print(f"\n--- Metricas de Esqueleto ---")
    print(f"Total de nos:                 {m['skeleton_total_nodes']}")
    print(f"Endpoints:                    {m['skeleton_endpoints']}")
    print(f"Pontos de ramificacao:        {m['skeleton_branch_points']}")
    print(f"Pontos regulares:             {m['skeleton_regular_points']}")
    print(f"Profundidade maxima:          {m['skeleton_max_depth']:.2f}")
    print(f"Comprimento medio dos ramos:  {m['skeleton_avg_branch_length']:.2f}")
    print(f"Numero de ramos:              {m['skeleton_num_branches']}")

    return m


def compare_roots(processors):
    """Compara metricas entre as duas raizes."""
    if len(processors) < 2:
        print("\nErro: Carregue ambas as raizes primeiro!")
        return {}

    print("\nCalculando metricas para comparacao...")
    metrics_dict = {}
    for name in ["b0207", "b0309"]:
        if name in processors:
            metrics_dict[name] = processors[name].compute_metrics()

    print("\n=== Comparacao entre Raizes ===\n")
    print(f"{'Metrica':<32} {'b0207':>15} {'b0309':>15}")
    print("-" * 64)

    metrics_to_show = [
        ("Volume (voxels)", "volume_voxels", False),
        ("Volume (mm3)", "volume_mm3", True),
        ("Area superficial", "surface_area", True),
        ("Compacidade", "compactness", True),
        ("Excentricidade", "eccentricity", True),
        ("Nos do esqueleto", "skeleton_total_nodes", False),
        ("Endpoints", "skeleton_endpoints", False),
        ("Pontos de ramificacao", "skeleton_branch_points", False),
        ("Profundidade maxima", "skeleton_max_depth", True),
        ("Comprimento medio ramos", "skeleton_avg_branch_length", True),
    ]

    for label, key, is_float in metrics_to_show:
        if "b0207" in metrics_dict and key in metrics_dict["b0207"]:
            v1 = metrics_dict["b0207"][key]
            v2 = metrics_dict["b0309"][key]
            if is_float:
                print(f"{label:<32} {v1:>15.2f} {v2:>15.2f}")
            else:
                print(f"{label:<32} {v1:>15} {v2:>15}")

    print("\n--- Analise ---\n")
    m1 = metrics_dict["b0207"]
    m2 = metrics_dict["b0309"]

    if m1['volume_mm3'] > m2['volume_mm3']:
        bigger, smaller = "b0207", "b0309"
    else:
        bigger, smaller = "b0309", "b0207"
    print(f"- {bigger} possui maior volume que {smaller}.")

    if m1['compactness'] > m2['compactness']:
        print(f"- b0207 e mais compacto (mais esferico).")
    else:
        print(f"- b0309 e mais compacto (mais esferico).")

    if m1['eccentricity'] > m2['eccentricity']:
        print(f"- b0207 e mais alongado (maior excentricidade).")
    else:
        print(f"- b0309 e mais alongado (maior excentricidade).")

    print(f"- {bigger} tem maior complexidade esqueletica "
          f"({metrics_dict[bigger]['skeleton_total_nodes']} vs "
          f"{metrics_dict[smaller]['skeleton_total_nodes']} nos).")

    return metrics_dict


def show_sync_view(processors):
    """Visualizacao sincronizada DVR + Isosuperficie."""
    name = select_root(processors)
    if not name or name not in processors:
        return

    proc = processors[name]
    grid = proc.to_imagedata()
    iso = proc.generate_isosurface()
    iso_smooth = proc.smooth_mesh(iso)
    iso_dec = proc.decimate_mesh(iso_smooth)

    pl = pv.Plotter(shape=(1, 2), border=False, title=f"DVR vs Iso - {name}")
    pl.subplot(0, 0)
    pl.add_text("DVR", font_size=12)
    pl.add_volume(grid, scalars="values", opacity="linear", shade=False, cmap="viridis")
    pl.subplot(0, 1)
    pl.add_text("Isosuperficie", font_size=12)
    pl.add_mesh(iso_dec, color="tan", smooth_shading=True)
    pl.link_views()
    pl.show(auto_close=False)
    capture_screenshot(pl, f"sync_{name}.png")
    pl.close()


def export_report(processors):
    """Exporta relatorio PDF."""
    print("\nGerando relatorio PDF...")

    if len(processors) < 2:
        print("Erro: Carregue ambas as raizes primeiro!")
        return

    metrics_dict = {}
    for name in ["b0207", "b0309"]:
        if name in processors:
            metrics_dict[name] = processors[name].compute_metrics()

    report = PDFReport("relatorio_raizes.pdf")
    filename = report.generate(processors, metrics_dict)
    print(f"\nRelatorio gerado: {filename}")


def reprerocess(processors):
    """Reaplica pre-processamento."""
    for name, proc in processors.items():
        print(f"Reprocessando {name}...")
        proc.preprocess()
        s = proc.volume.shape
        print(f"  {name}: {s[0]} fatias, {s[1]}x{s[2]}")
    print("\nPre-processamento reaplicado!")


def main():
    """Funcao principal - menu CLI."""
    print("=" * 50)
    print("  3o Trabalho Pratico - Visao Computacional")
    print("=" * 50)

    # Carregar raizes automaticamente
    processors = {}
    base_dir = os.path.dirname(os.path.abspath(__file__))

    for name in ["b0207", "b0309"]:
        folder = os.path.join(base_dir, name)
        if os.path.isdir(folder):
            try:
                proc = VolumeProcessor(name)
                n_images = proc.load(folder)
                proc.preprocess()
                processors[name] = proc
                s = proc.volume.shape
                print(f"  {name}: {n_images} imagens, {s[0]}x{s[1]}x{s[2]} [OK]")
            except Exception as e:
                print(f"  {name}: Erro - {e}")
        else:
            print(f"  {name}: Pasta nao encontrada")

    if len(processors) < 2:
        print("\nAviso: Nem todas as raizes foram carregadas!")

    # Menu principal
    while True:
        print("\n" + "=" * 50)
        print("  Menu Principal")
        print("=" * 50)
        print(f"  Raizes carregadas: {', '.join(processors.keys())}")
        print("\n  1  - Gerar DVR")
        print("  2  - Gerar Isosuperficie (original)")
        print("  3  - Aplicar Suavizacao (Laplacian)")
        print("  4  - Aplicar Decimacao")
        print("  5  - Gerar Esqueleto")
        print("  6  - Visualizar Isosuperficie + Esqueleto")
        print("  7  - Calcular Metricas")
        print("  8  - Comparar Raizes")
        print("  9  - Visualizacao Sincronizada (DVR + Iso)")
        print("  10 - Exportar Relatorio PDF")
        print("  11 - Reaplicar Pre-processamento")
        print("  0  - Sair")
        print()

        choice = input("Escolha uma opcao: ").strip()

        if choice == "1":
            show_dvr(processors)
        elif choice == "2":
            show_isosurface(processors)
        elif choice == "3":
            apply_smoothing(processors)
        elif choice == "4":
            apply_decimation(processors)
        elif choice == "5":
            show_skeleton(processors)
        elif choice == "6":
            show_skeleton_combined(processors)
        elif choice == "7":
            compute_metrics(processors)
        elif choice == "8":
            compare_roots(processors)
        elif choice == "9":
            show_sync_view(processors)
        elif choice == "10":
            export_report(processors)
        elif choice == "11":
            reprerocess(processors)
        elif choice == "0":
            print("\nSaindo...")
            break
        else:
            print("\nOpcao invalida!")


if __name__ == "__main__":
    main()
