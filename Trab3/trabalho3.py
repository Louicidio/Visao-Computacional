import sys
import os
import glob
import numpy as np
import pyvista as pv
from PIL import Image
from skimage import morphology, filters
from skimage.measure import label
from scipy import ndimage
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                              QHBoxLayout, QPushButton, QLabel, QTextEdit,
                              QGroupBox, QMenu, QGridLayout)
from PyQt5.QtCore import Qt
#VAMOOOOOOOOOOOOOOOOOOOOOOO
# Parameters internos
SMOOTH_ITER = 30
DECIMATE_RATIO = 0.5
BORDER_PX = 60


class VolumeProcessor:

    def __init__(self):
        self.volume_raw = None
        self.volume = None
        self.binary = None
        self.threshold_value = None
        self.name = ""
        self.spacing = (1.0, 1.0, 1.0)

    def load(self, folder_path):
        files = sorted(glob.glob(os.path.join(folder_path, "*.png")))
        if not files:
            raise FileNotFoundError(f"Nenhuma imagem PNG em {folder_path}")
        slices = []
        for f in files:
            img = Image.open(f).convert('L')
            slices.append(np.array(img, dtype=np.uint8))
        self.volume_raw = np.stack(slices, axis=0)
        self.volume = self.volume_raw.copy()
        self.name = os.path.basename(os.path.normpath(folder_path))
        return self.volume

    def preprocess(self):
        vol = self.volume_raw.copy()

        from skimage.filters import gaussian
        vol_smooth = gaussian(vol.astype(np.float32), sigma=1.0)

        # ----------------------------------------------------------------
        # CONVENCAO CORRETA (confirmada pela imagem real):
        #   - Fundo/gel   = pixels CLAROS (alta intensidade)
        #   - Raiz        = pixels ESCUROS (baixa intensidade)
        #
        # O volume mascarado tem pixels=0 fora do cilindro.
        # Dentro do cilindro: fundo claro (~200-255), raiz escura (~20-100)
        #
        # Estrategia:
        #   1. Pega pixels NAO-ZERO dentro do cilindro para calcular threshold
        #   2. Otsu separa escuro (raiz) de claro (fundo)
        #   3. binary_mask = pixels ABAIXO do threshold
        # ----------------------------------------------------------------
        z, h, w = vol.shape
        Y, X = np.ogrid[:h, :w]
        center_h, center_w = h // 2, w // 2
        radius = min(center_h, center_w) - BORDER_PX
        mask_cylinder = (Y - center_h)**2 + (X - center_w)**2 <= radius**2

        # Pixels dentro do cilindro E nao-zero (ignora borda preta do scanner)
        inside_mask = np.zeros((z, h, w), dtype=bool)
        inside_mask[:, mask_cylinder] = True
        pixels_inside = vol_smooth[inside_mask & (vol_smooth > 0)]

        if len(pixels_inside) == 0:
            # fallback: usa todos os pixels nao-zero
            pixels_inside = vol_smooth[vol_smooth > 0].ravel()

        # Otsu sobre pixels dentro do cilindro
        t_otsu = float(filters.threshold_otsu(pixels_inside))
        self.threshold_value = t_otsu

        # Raiz = escura = abaixo do Otsu
        # Exclui pixels = 0 (fora do scanner / fundo externo)
        binary_mask = (vol_smooth > 0) & (vol_smooth < t_otsu)

        # Aplica mascara cilindrica
        binary_mask[:, ~mask_cylinder] = False

        # Remove ruido pequeno (particulas de solo, artefatos)
        min_size = max(100, int(binary_mask.sum() * 0.001))
        binary_mask = morphology.remove_small_objects(binary_mask, min_size=min_size)

        # Closing leve para fechar lacunas finas dentro dos ramos
        binary_mask = morphology.closing(binary_mask, morphology.ball(1))

        # fill_holes fatia por fatia (2D) — nunca em 3D
        filled = np.zeros_like(binary_mask)
        for i in range(binary_mask.shape[0]):
            filled[i] = ndimage.binary_fill_holes(binary_mask[i])
        binary_mask = filled

        # Mantém componentes com pelo menos 3% do tamanho do maior
        # (ramos finos podem ser bem menores que o corpo principal)
        labels = label(binary_mask)
        if labels.max() > 0:
            tamanhos = np.bincount(labels.flat)
            tamanhos[0] = 0
            max_size = tamanhos.max()
            valid = np.where(tamanhos >= max_size * 0.03)[0]
            binary_mask = np.isin(labels, valid)

        self.binary = binary_mask
        vol[~self.binary] = 0

        # Debug: imprime informacoes de segmentacao no console
        voxels_found = int(binary_mask.sum())
        print(f"[{self.name}] t_otsu={t_otsu:.1f} | "
              f"pixels_inside range: [{pixels_inside.min():.1f}, {pixels_inside.max():.1f}] | "
              f"voxels segmentados: {voxels_found}")

        coords = np.argwhere(self.binary)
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

    def to_imagedata(self):
        """
        Converte volume (shape: nz, ny, nx) para pv.ImageData.
        Convencao: flatten('C') com dimensions=(nx,ny,nz) mapeia
        [iz,iy,ix] -> posicao (ix*sx, iy*sy, iz*sz) no espaco PyVista.
        """
        grid = pv.ImageData()
        nz, ny, nx = self.volume.shape
        grid.dimensions = (nx, ny, nz)
        grid.spacing = self.spacing
        grid.point_data["values"] = self.volume.flatten(order='C').astype(np.float32)
        return grid

    def to_imagedata_binary(self):
        """
        Converte a mascara binaria para ImageData.
        Usa a mesma convencao de to_imagedata().
        O contour em 0.5 gera a superficie exata da mascara binaria.
        """
        grid = pv.ImageData()
        nz, ny, nx = self.binary.shape
        grid.dimensions = (nx, ny, nz)
        grid.spacing = self.spacing
        binary_float = self.binary.astype(np.float32)
        grid.point_data["mask"] = binary_float.flatten(order='C')
        return grid

    def generate_isosurface(self):
        # Gera isosuperficie a partir da mascara binaria (0.5 = borda exata)
        # Isso e independente da intensidade dos pixels e sempre correto
        grid = self.to_imagedata_binary()
        iso = grid.contour(isosurfaces=[0.5], scalars="mask")
        if SMOOTH_ITER > 0 and iso.n_points > 0:
            iso = iso.smooth(n_iter=SMOOTH_ITER, relaxation_factor=0.1)
        if 0 < DECIMATE_RATIO < 1 and iso.n_points > 0:
            iso = iso.decimate(DECIMATE_RATIO)
        return iso

    def generate_skeleton(self):
        """
        Gera o esqueleto e converte para coordenadas 3D usando a MESMA
        convencao de to_imagedata():
          ponto[iz, iy, ix]  ->  (ix*sx, iy*sy, iz*sz)
        """
        # Sem erosao: raizes tem ramos finos que sao destruidos pelo ball(1)
        # Apenas remove objetos minusculos isolados
        binary_clean = morphology.remove_small_objects(
            self.binary > 0, min_size=50
        )
        skel = morphology.skeletonize(binary_clean)

        # argwhere retorna (N, 3) com colunas [iz, iy, ix]
        coords_zyx = np.argwhere(skel)
        if len(coords_zyx) == 0:
            return pv.PolyData(), skel

        sx, sy, sz = self.spacing

        # MESMA convencao do ImageData: (ix*sx, iy*sy, iz*sz)
        coords_3d = np.column_stack([
            coords_zyx[:, 2] * sx,   # ix -> posicao X
            coords_zyx[:, 1] * sy,   # iy -> posicao Y
            coords_zyx[:, 0] * sz,   # iz -> posicao Z
        ]).astype(float)

        n_pts = len(coords_3d)

        # Dicionario de lookup por (ix, iy, iz) para montar arestas
        coord_to_idx = {}
        for i in range(n_pts):
            ix = int(coords_zyx[i, 2])
            iy = int(coords_zyx[i, 1])
            iz = int(coords_zyx[i, 0])
            coord_to_idx[(ix, iy, iz)] = i

        offsets = [(dx, dy, dz)
                   for dx in (-1, 0, 1)
                   for dy in (-1, 0, 1)
                   for dz in (-1, 0, 1)
                   if not (dx == 0 and dy == 0 and dz == 0)]

        lines = []
        for i in range(n_pts):
            ix = int(coords_zyx[i, 2])
            iy = int(coords_zyx[i, 1])
            iz = int(coords_zyx[i, 0])
            for dx, dy, dz in offsets:
                j = coord_to_idx.get((ix + dx, iy + dy, iz + dz))
                if j is not None and j > i:
                    lines.append([2, i, j])

        cloud = pv.PolyData(coords_3d)
        if lines:
            cloud.lines = np.hstack(lines)
        return cloud, skel

    def compute_metrics(self):
        metrics = {}
        binary = self.binary > 0
        voxel_count = int(np.sum(binary))
        metrics['volume_voxels'] = voxel_count
        metrics['volume_mm3'] = float(voxel_count * np.prod(self.spacing))

        iso = self.generate_isosurface()
        metrics['surface_area'] = float(iso.area) if iso.n_points > 0 else 0.0

        V = metrics['volume_mm3']
        A = metrics['surface_area']
        metrics['compactness'] = float(36 * np.pi * V ** 2 / A ** 3) if A > 0 else 0.0

        coords = np.argwhere(binary).astype(float)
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

        _, skel = self.generate_skeleton()
        skel_points = np.argwhere(skel)
        metrics['skeleton_total_length'] = int(len(skel_points))
        if len(skel_points) > 0:
            kernel = np.ones((3, 3, 3), dtype=int)
            kernel[1, 1, 1] = 0
            neighbors = ndimage.convolve(
                skel.astype(int), kernel, mode='constant', cval=0
            )
            neighbor_count = neighbors[skel > 0]
            metrics['skeleton_endpoints'] = int(np.sum(neighbor_count == 1))
            metrics['skeleton_branch_points'] = int(np.sum(neighbor_count >= 3))
            metrics['skeleton_regular_points'] = int(np.sum(neighbor_count == 2))
            n_branches = max(1, (metrics['skeleton_endpoints']
                                 + metrics['skeleton_branch_points'] - 1))
            metrics['skeleton_num_branches'] = n_branches
            metrics['skeleton_tortuosity'] = float(len(skel_points) / n_branches)
        else:
            metrics['skeleton_endpoints'] = 0
            metrics['skeleton_branch_points'] = 0
            metrics['skeleton_regular_points'] = 0
            metrics['skeleton_num_branches'] = 0
            metrics['skeleton_tortuosity'] = 0.0
        return metrics


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("3o Trabalho Pratico - Visao Computacional")
        self.setMinimumSize(700, 550)
        self.procs = {}
        self._setup_ui()
        self._auto_load()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        status_group = QGroupBox("Status")
        status_layout = QVBoxLayout()
        self.lbl_b0207 = QLabel("b0207: nao carregado")
        self.lbl_b0309 = QLabel("b0309: nao carregado")
        status_layout.addWidget(self.lbl_b0207)
        status_layout.addWidget(self.lbl_b0309)
        status_group.setLayout(status_layout)
        layout.addWidget(status_group)

        ops_group = QGroupBox("Operacoes")
        ops_layout = QVBoxLayout()

        self.btn_dvr = self._make_btn_menu("a) DVR (Direct Volume Rendering)",
                                           self._show_dvr)
        ops_layout.addWidget(self.btn_dvr)

        self.btn_iso = self._make_btn_menu("b) Isosuperficie + Suavizacao + Decimacao",
                                           self._show_isosurface)
        ops_layout.addWidget(self.btn_iso)

        self.btn_skel = self._make_btn_menu("c) Esqueleto + Isosuperficie",
                                            self._show_skeleton_combined)
        ops_layout.addWidget(self.btn_skel)

        self.btn_metrics = self._make_btn_menu("d) Calcular Metricas",
                                               self._compute_metrics)
        ops_layout.addWidget(self.btn_metrics)

        self.btn_split = self._make_btn_menu("e) Janela Dividida (DVR + Iso sincronizada)",
                                             self._show_split_view)
        ops_layout.addWidget(self.btn_split)

        self.btn_pre = QPushButton("Reaplicar Pre-processamento")
        self.btn_pre.clicked.connect(self._reprerocess)
        ops_layout.addWidget(self.btn_pre)

        ops_group.setLayout(ops_layout)
        layout.addWidget(ops_group)

        results_group = QGroupBox("Resultados / Metricas / Relatorio")
        results_layout = QVBoxLayout()
        self.txt_output = QTextEdit()
        self.txt_output.setReadOnly(True)
        results_layout.addWidget(self.txt_output)
        results_group.setLayout(results_layout)
        layout.addWidget(results_group, 1)

    def _make_btn_menu(self, text, handler):
        btn = QPushButton(text)
        menu = QMenu(btn)
        menu.addAction("b0207", lambda: handler("b0207"))
        menu.addAction("b0309", lambda: handler("b0309"))
        btn.setMenu(menu)
        return btn

    def _base_dir(self):
        return os.path.dirname(os.path.abspath(__file__))

    def _auto_load(self):
        for name in ["b0207", "b0309"]:
            folder = os.path.join(self._base_dir(), name)
            if not os.path.isdir(folder):
                continue
            try:
                proc = VolumeProcessor()
                proc.load(folder)
                proc.preprocess()
                self.procs[name] = proc
            except Exception as e:
                self.txt_output.append(f"Erro ao carregar {name}: {e}")
        self._update_status()

    def _update_status(self):
        for name in ["b0207", "b0309"]:
            lbl = self.lbl_b0207 if name == "b0207" else self.lbl_b0309
            if name in self.procs:
                s = self.procs[name].volume.shape
                lbl.setText(f"{name}: {s[0]} fatias, {s[1]}x{s[2]} voxels [OK]")
                lbl.setStyleSheet("color: green")
            else:
                lbl.setText(f"{name}: nao encontrado")
                lbl.setStyleSheet("color: red")

    def _reprerocess(self):
        for name, proc in self.procs.items():
            proc.preprocess()
        self._update_status()
        self.txt_output.append("Pre-processamento reaplicado em ambas as raizes.")

    def _show_dvr(self, name):
        proc = self.procs.get(name)
        if proc is None:
            return
        # DVR do volume mascarado: raiz = pixels escuros
        # Opacity invertida: pixels escuros (raiz) = opacos, claros = transparentes
        grid = proc.to_imagedata()
        pl = pv.Plotter(title=f"DVR - {name}")
        pl.add_volume(grid, scalars="values", opacity="linear_r",
                      shade=True, cmap="bone_r",
                      clim=[0, int(proc.volume.max())])
        pl.show()

    def _show_isosurface(self, name):
        proc = self.procs.get(name)
        if proc is None:
            return
        iso = proc.generate_isosurface()
        pl = pv.Plotter(title=f"Isosuperficie - {name}")
        pl.add_mesh(iso, color="tan", smooth_shading=True, show_edges=False)
        pl.show()

    def _show_skeleton_combined(self, name):
        proc = self.procs.get(name)
        if proc is None:
            return
        iso = proc.generate_isosurface()
        skel_poly, _ = proc.generate_skeleton()
        pl = pv.Plotter(title=f"Esqueleto + Iso - {name}")
        pl.add_mesh(iso, color="tan", opacity=0.3, smooth_shading=True)
        if skel_poly.n_points > 0:
            if skel_poly.n_lines > 0:
                pl.add_mesh(skel_poly, color="blue", line_width=2)
            else:
                pl.add_mesh(skel_poly, color="blue", point_size=5,
                            render_points_as_spheres=True)
        pl.show()

    def _show_split_view(self, name):
        proc = self.procs.get(name)
        if proc is None:
            return
        grid = proc.to_imagedata()
        iso = proc.generate_isosurface()
        pl = pv.Plotter(shape=(1, 2), border=False,
                        title=f"DVR vs Iso - {name}")
        pl.subplot(0, 0)
        pl.add_text("DVR", font_size=12)
        pl.add_volume(grid, scalars="values", opacity="linear_r",
                      shade=True, cmap="bone_r",
                      clim=[0, int(proc.volume.max())])
        pl.subplot(0, 1)
        pl.add_text("Isosuperficie", font_size=12)
        pl.add_mesh(iso, color="tan", smooth_shading=True)
        pl.link_views()
        pl.show()

    def _compute_metrics(self, name):
        proc = self.procs.get(name)
        if proc is None:
            return
        self.txt_output.append(f"--- Calculando metricas: {name} ---")
        QApplication.processEvents()
        m = proc.compute_metrics()
        text = f"\n=== Metricas: {name} ===\n"
        text += f"Volume (voxels):              {m['volume_voxels']}\n"
        text += f"Volume (mm3):                 {m['volume_mm3']:.2f}\n"
        text += f"Area de Superficie:           {m['surface_area']:.2f}\n"
        text += f"Compacidade (36pi*V^2/A^3):   {m['compactness']:.4f}\n"
        text += f"Excentricidade:               {m['eccentricity']:.4f}\n"
        text += f"\n--- Metricas de Esqueleto ---\n"
        text += f"Comprimento total (voxels):   {m['skeleton_total_length']}\n"
        text += f"Endpoints:                    {m['skeleton_endpoints']}\n"
        text += f"Pontos de ramificacao:        {m['skeleton_branch_points']}\n"
        text += f"Pontos regulares:             {m['skeleton_regular_points']}\n"
        text += f"Ramos (estimado):             {m['skeleton_num_branches']}\n"
        text += f"Tortuosidade media:           {m['skeleton_tortuosity']:.4f}\n"
        self.txt_output.append(text)
        if len(self.procs) == 2:
            other = "b0309" if name == "b0207" else "b0207"
            if other in self.procs:
                self.txt_output.append(f"\n(Use 'd) Calcular Metricas' -> '{other}' "
                                       f"para comparar as duas raizes.)")


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()