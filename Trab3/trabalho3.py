import sys
import os
import glob
import numpy as np
import pyvista as pv
from PIL import Image
from skimage import morphology
from scipy import ndimage
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                              QHBoxLayout, QPushButton, QComboBox, QLabel,
                              QTextEdit, QGroupBox, QFileDialog,
                              QSpinBox, QDoubleSpinBox, QMessageBox, QScrollArea)
from PyQt5.QtCore import Qt


class VolumeProcessor:

    def __init__(self):
        self.volume_raw = None
        self.volume = None
        self.name = ""
        self.spacing = (1.0, 1.0, 1.0)

    def load(self, folder_path):
        files = sorted(glob.glob(os.path.join(folder_path, "*.png")))
        if not files:
            raise FileNotFoundError(f"Nenhuma imagem PNG encontrada em {folder_path}")
        slices = []
        for f in files:
            img = Image.open(f).convert('L')
            slices.append(np.array(img, dtype=np.uint8))
        self.volume_raw = np.stack(slices, axis=0)
        self.volume = self.volume_raw.copy()
        self.name = os.path.basename(os.path.normpath(folder_path))
        return self.volume

    def preprocess(self, border_px=10, threshold=15):
        vol = self.volume_raw.copy()
        if border_px > 0:
            h, w = vol.shape[1], vol.shape[2]
            if border_px < h // 2 and border_px < w // 2:
                vol = vol[:, border_px:h - border_px, border_px:w - border_px]
        mask = vol > threshold
        coords = np.argwhere(mask)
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
        self.volume = vol
        return vol

    def to_imagedata(self):
        grid = pv.ImageData()
        nz, ny, nx = self.volume.shape
        grid.dimensions = (nx, ny, nz)
        grid.spacing = self.spacing
        grid.point_data["values"] = self.volume.flatten(order='C').astype(np.float32)
        return grid

    def generate_isosurface(self, threshold=128, smooth_iter=30, decimate_ratio=0.5):
        grid = self.to_imagedata()
        iso = grid.contour(isosurfaces=[float(threshold)], scalars="values")
        if smooth_iter > 0 and iso.n_points > 0:
            iso = iso.smooth(n_iter=smooth_iter, relaxation_factor=0.1)
        if 0 < decimate_ratio < 1 and iso.n_points > 0:
            iso = iso.decimate(decimate_ratio)
        return iso

    def generate_skeleton(self, threshold=128):
        binary = self.volume > threshold
        skel = morphology.skeletonize(binary)
        return skel

    def compute_metrics(self, threshold=128):
        metrics = {}
        vol_spacing = np.prod(self.spacing)
        binary = self.volume > threshold
        voxel_count = int(np.sum(binary))
        metrics['volume_voxels'] = voxel_count
        metrics['volume_mm3'] = float(voxel_count * vol_spacing)

        iso = self.generate_isosurface(threshold=threshold, smooth_iter=10, decimate_ratio=0.3)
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
            if eigenvalues[0] > 0:
                metrics['eccentricity'] = float(np.sqrt(1 - eigenvalues[2] / eigenvalues[0]))
            else:
                metrics['eccentricity'] = 0.0
        else:
            metrics['eccentricity'] = 0.0

        skel = self.generate_skeleton(threshold)
        skel_points = np.argwhere(skel)
        metrics['skeleton_total_length'] = int(len(skel_points))

        if len(skel_points) > 0:
            kernel = np.ones((3, 3, 3), dtype=int)
            kernel[1, 1, 1] = 0
            neighbors = ndimage.convolve(skel.astype(int), kernel, mode='constant', cval=0)
            neighbor_count = neighbors[skel > 0]
            endpoints = int(np.sum(neighbor_count == 1))
            branch_points = int(np.sum(neighbor_count >= 3))
            regular_points = int(np.sum(neighbor_count == 2))
            metrics['skeleton_endpoints'] = endpoints
            metrics['skeleton_branch_points'] = branch_points
            metrics['skeleton_regular_points'] = regular_points
            n_branches = max(1, endpoints + branch_points - 1)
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
        self.setMinimumSize(1000, 750)
        self.processors = {}
        self.current_root = None
        self._setup_ui()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(420)
        scroll_widget = QWidget()
        controls = QVBoxLayout(scroll_widget)

        grp_load = QGroupBox("1. Carregamento de Volumes")
        lay_load = QVBoxLayout()
        self.btn_load_b0207 = QPushButton("Carregar b0207")
        self.btn_load_b0207.clicked.connect(lambda: self._load_volume("b0207"))
        lay_load.addWidget(self.btn_load_b0207)
        self.btn_load_b0309 = QPushButton("Carregar b0309")
        self.btn_load_b0309.clicked.connect(lambda: self._load_volume("b0309"))
        lay_load.addWidget(self.btn_load_b0309)
        self.lbl_status = QLabel("Nenhum volume carregado")
        self.lbl_status.setWordWrap(True)
        lay_load.addWidget(self.lbl_status)
        grp_load.setLayout(lay_load)
        controls.addWidget(grp_load)

        grp_sel = QGroupBox("2. Raiz Ativa")
        lay_sel = QVBoxLayout()
        self.combo_root = QComboBox()
        self.combo_root.currentTextChanged.connect(self._on_root_changed)
        lay_sel.addWidget(self.combo_root)
        grp_sel.setLayout(lay_sel)
        controls.addWidget(grp_sel)

        grp_pre = QGroupBox("3. Pre-processamento")
        lay_pre = QVBoxLayout()
        lay_border = QHBoxLayout()
        lay_border.addWidget(QLabel("Borda (px):"))
        self.spin_border = QSpinBox()
        self.spin_border.setRange(0, 50)
        self.spin_border.setValue(10)
        lay_border.addWidget(self.spin_border)
        lay_pre.addLayout(lay_border)
        lay_thresh = QHBoxLayout()
        lay_thresh.addWidget(QLabel("Threshold fundo:"))
        self.spin_thresh = QSpinBox()
        self.spin_thresh.setRange(0, 255)
        self.spin_thresh.setValue(15)
        lay_thresh.addWidget(self.spin_thresh)
        lay_pre.addLayout(lay_thresh)
        self.btn_preprocess = QPushButton("Aplicar Pre-processamento")
        self.btn_preprocess.clicked.connect(self._preprocess)
        lay_pre.addWidget(self.btn_preprocess)
        grp_pre.setLayout(lay_pre)
        controls.addWidget(grp_pre)

        grp_params = QGroupBox("4. Parametros Isosuperficie")
        lay_params = QVBoxLayout()
        lay_iso_val = QHBoxLayout()
        lay_iso_val.addWidget(QLabel("Valor iso:"))
        self.spin_iso_val = QSpinBox()
        self.spin_iso_val.setRange(0, 255)
        self.spin_iso_val.setValue(128)
        lay_iso_val.addWidget(self.spin_iso_val)
        lay_params.addLayout(lay_iso_val)
        lay_smooth = QHBoxLayout()
        lay_smooth.addWidget(QLabel("Suavizacao (iter):"))
        self.spin_smooth = QSpinBox()
        self.spin_smooth.setRange(0, 200)
        self.spin_smooth.setValue(30)
        lay_smooth.addWidget(self.spin_smooth)
        lay_params.addLayout(lay_smooth)
        lay_dec = QHBoxLayout()
        lay_dec.addWidget(QLabel("Decimacao (0-0.99):"))
        self.spin_dec = QDoubleSpinBox()
        self.spin_dec.setRange(0.0, 0.99)
        self.spin_dec.setValue(0.5)
        self.spin_dec.setSingleStep(0.1)
        lay_dec.addWidget(self.spin_dec)
        lay_params.addLayout(lay_dec)
        grp_params.setLayout(lay_params)
        controls.addWidget(grp_params)

        grp_vis = QGroupBox("5. Visualizacoes")
        lay_vis = QVBoxLayout()
        self.btn_dvr = QPushButton("a) DVR (Direct Volume Rendering)")
        self.btn_dvr.clicked.connect(self._show_dvr)
        lay_vis.addWidget(self.btn_dvr)
        self.btn_iso = QPushButton("b) Isosuperficie + Suavizacao + Decimacao")
        self.btn_iso.clicked.connect(self._show_isosurface)
        lay_vis.addWidget(self.btn_iso)
        self.btn_skel = QPushButton("c) Esqueleto + Isosuperficie")
        self.btn_skel.clicked.connect(self._show_skeleton_combined)
        lay_vis.addWidget(self.btn_skel)
        self.btn_split = QPushButton("e) Janela Dividida (DVR + Iso sincronizada)")
        self.btn_split.clicked.connect(self._show_split_view)
        lay_vis.addWidget(self.btn_split)
        grp_vis.setLayout(lay_vis)
        controls.addWidget(grp_vis)

        grp_met = QGroupBox("6. Metricas")
        lay_met = QVBoxLayout()
        self.btn_metrics = QPushButton("d) Calcular Metricas")
        self.btn_metrics.clicked.connect(self._compute_metrics)
        lay_met.addWidget(self.btn_metrics)
        self.btn_compare = QPushButton("Comparar Ambas as Raizes")
        self.btn_compare.clicked.connect(self._compare_metrics)
        lay_met.addWidget(self.btn_compare)
        grp_met.setLayout(lay_met)
        controls.addWidget(grp_met)

        controls.addStretch()
        scroll.setWidget(scroll_widget)
        main_layout.addWidget(scroll)

        right_panel = QVBoxLayout()
        right_panel.addWidget(QLabel("Resultados e Metricas:"))
        self.txt_metrics = QTextEdit()
        self.txt_metrics.setReadOnly(True)
        self.txt_metrics.setMinimumWidth(450)
        right_panel.addWidget(self.txt_metrics)
        main_layout.addLayout(right_panel, 1)

    def _get_base_dir(self):
        return os.path.dirname(os.path.abspath(__file__))

    def _load_volume(self, root_name):
        folder = os.path.join(self._get_base_dir(), root_name)
        if not os.path.isdir(folder):
            folder = QFileDialog.getExistingDirectory(self, f"Selecionar pasta {root_name}")
            if not folder:
                return
        self.lbl_status.setText(f"Carregando {root_name}...")
        QApplication.processEvents()
        try:
            proc = VolumeProcessor()
            proc.load(folder)
            self.processors[root_name] = proc
            if self.combo_root.findText(root_name) == -1:
                self.combo_root.addItem(root_name)
            self.combo_root.setCurrentText(root_name)
            self.current_root = root_name
            shape = proc.volume.shape
            self.lbl_status.setText(f"{root_name} carregado: {shape[0]} fatias, {shape[1]}x{shape[2]}")
        except Exception as e:
            QMessageBox.critical(self, "Erro", f"Erro ao carregar volume:\n{e}")

    def _get_processor(self):
        if not self.current_root or self.current_root not in self.processors:
            QMessageBox.warning(self, "Aviso", "Carregue um volume primeiro!")
            return None
        return self.processors[self.current_root]

    def _on_root_changed(self, text):
        if text and text in self.processors:
            self.current_root = text
            proc = self.processors[text]
            shape = proc.volume.shape
            self.lbl_status.setText(f"{text}: {shape[0]} fatias, {shape[1]}x{shape[2]}")

    def _preprocess(self):
        proc = self._get_processor()
        if proc is None:
            return
        border = self.spin_border.value()
        thresh = self.spin_thresh.value()
        proc.preprocess(border_px=border, threshold=thresh)
        shape = proc.volume.shape
        self.lbl_status.setText(f"Pre-processado: {shape[0]} fatias, {shape[1]}x{shape[2]}")
        QMessageBox.information(self, "Pre-processamento",
                                f"Volume pre-processado com sucesso!\n"
                                f"Nova dimensao: {shape[0]} x {shape[1]} x {shape[2]}")

    def _show_dvr(self):
        proc = self._get_processor()
        if proc is None:
            return
        grid = proc.to_imagedata()
        pl = pv.Plotter(title=f"DVR - {proc.name}")
        pl.add_volume(grid, scalars="values", opacity="linear", shade=False,
                      cmap="viridis")
        pl.add_text(f"DVR - {proc.name}", font_size=10)
        pl.show()

    def _show_isosurface(self):
        proc = self._get_processor()
        if proc is None:
            return
        iso_val = self.spin_iso_val.value()
        smooth = self.spin_smooth.value()
        dec = self.spin_dec.value()
        self.lbl_status.setText("Gerando isosuperficie...")
        QApplication.processEvents()
        iso = proc.generate_isosurface(threshold=iso_val, smooth_iter=smooth,
                                       decimate_ratio=dec)
        self.lbl_status.setText(f"Isosuperficie gerada: {iso.n_points} pontos, {iso.n_faces} faces")
        pl = pv.Plotter(title=f"Isosuperficie - {proc.name}")
        pl.add_mesh(iso, color="tan", smooth_shading=True, show_edges=False)
        pl.add_text(f"Isosuperficie - {proc.name}\n{iso.n_points} pts, {iso.n_faces} faces",
                    font_size=10)
        pl.show()

    def _show_skeleton_combined(self):
        proc = self._get_processor()
        if proc is None:
            return
        iso_val = self.spin_iso_val.value()
        self.lbl_status.setText("Gerando esqueleto + isosuperficie...")
        QApplication.processEvents()
        iso = proc.generate_isosurface(threshold=iso_val, smooth_iter=20,
                                       decimate_ratio=0.5)
        skel = proc.generate_skeleton(threshold=iso_val)
        skel_points = np.argwhere(skel).astype(float)
        pl = pv.Plotter(title=f"Esqueleto + Iso - {proc.name}")
        pl.add_mesh(iso, color="tan", opacity=0.3, smooth_shading=True)
        if len(skel_points) > 0:
            skel_cloud = pv.PolyData(skel_points)
            pl.add_mesh(skel_cloud, color="red", point_size=2,
                        render_points_as_spheres=True)
        pl.add_text(f"Esqueleto + Iso - {proc.name}\n{len(skel_points)} pts esqueleto",
                    font_size=10)
        self.lbl_status.setText(f"Esqueleto: {len(skel_points)} pontos")
        pl.show()

    def _show_split_view(self):
        proc = self._get_processor()
        if proc is None:
            return
        iso_val = self.spin_iso_val.value()
        self.lbl_status.setText("Gerando janela dividida...")
        QApplication.processEvents()
        grid = proc.to_imagedata()
        iso = proc.generate_isosurface(threshold=iso_val)
        pl = pv.Plotter(shape=(1, 2), border=False,
                        title=f"DVR vs Iso - {proc.name}")
        pl.subplot(0, 0)
        pl.add_text("DVR", font_size=12, position='upper_left')
        pl.add_volume(grid, scalars="values", opacity="linear", shade=False,
                      cmap="viridis")
        pl.subplot(0, 1)
        pl.add_text("Isosuperficie", font_size=12, position='upper_left')
        pl.add_mesh(iso, color="tan", smooth_shading=True)
        pl.link_views()
        self.lbl_status.setText("Janela dividida aberta")
        pl.show()

    def _compute_metrics(self):
        proc = self._get_processor()
        if proc is None:
            return
        self.lbl_status.setText("Calculando metricas... aguarde.")
        QApplication.processEvents()
        iso_val = self.spin_iso_val.value()
        try:
            metrics = proc.compute_metrics(threshold=iso_val)
        except Exception as e:
            QMessageBox.critical(self, "Erro", f"Erro ao calcular metricas:\n{e}")
            return
        text = f"=== Metricas: {proc.name} ===\n\n"
        text += f"Volume (voxels):              {metrics['volume_voxels']}\n"
        text += f"Volume (mm3):                 {metrics['volume_mm3']:.2f}\n"
        text += f"Area de Superficie:           {metrics['surface_area']:.2f}\n"
        text += f"Compacidade (36piV2/A3):     {metrics['compactness']:.6f}\n"
        text += f"Excentricidade:               {metrics['eccentricity']:.6f}\n"
        text += f"\n--- Metricas de Esqueleto ---\n"
        text += f"Comprimento total (voxels):   {metrics['skeleton_total_length']}\n"
        text += f"N endpoints:                  {metrics['skeleton_endpoints']}\n"
        text += f"N pontos de ramificacao:      {metrics['skeleton_branch_points']}\n"
        text += f"N pontos regulares:           {metrics['skeleton_regular_points']}\n"
        text += f"N de ramos (estimado):        {metrics['skeleton_num_branches']}\n"
        text += f"Tortuosidade media:           {metrics['skeleton_tortuosity']:.4f}\n"
        self.txt_metrics.setText(text)
        self.lbl_status.setText(f"Metricas de {proc.name} calculadas.")

    def _compare_metrics(self):
        if len(self.processors) < 2:
            QMessageBox.warning(self, "Aviso",
                                "Carregue ambas as raizes (b0207 e b0309) para comparar!")
            return
        self.lbl_status.setText("Calculando metricas para comparacao...")
        QApplication.processEvents()
        iso_val = self.spin_iso_val.value()
        names = sorted(self.processors.keys())
        all_metrics = {}
        for name in names:
            proc = self.processors[name]
            all_metrics[name] = proc.compute_metrics(threshold=iso_val)

        text = "=== Comparacao entre Raizes ===\n\n"
        header = f"{'Metrica':<32} {names[0]:>15} {names[1]:>15}\n"
        text += header
        text += "-" * 64 + "\n"
        keys_labels = [
            ('volume_voxels', 'Volume (voxels)'),
            ('volume_mm3', 'Volume (mm3)'),
            ('surface_area', 'Area superficie'),
            ('compactness', 'Compacidade'),
            ('eccentricity', 'Excentricidade'),
            ('skeleton_total_length', 'Esq. comprimento'),
            ('skeleton_endpoints', 'Esq. endpoints'),
            ('skeleton_branch_points', 'Esq. ramificacoes'),
            ('skeleton_num_branches', 'Esq. n.ramos'),
            ('skeleton_tortuosity', 'Esq. tortuosidade'),
        ]
        for key, label in keys_labels:
            v0 = all_metrics[names[0]][key]
            v1 = all_metrics[names[1]][key]
            if isinstance(v0, float):
                text += f"{label:<32} {v0:>15.4f} {v1:>15.4f}\n"
            else:
                text += f"{label:<32} {v0:>15} {v1:>15}\n"
        text += "\n--- Analise ---\n\n"
        m0, m1 = all_metrics[names[0]], all_metrics[names[1]]
        if m0['volume_mm3'] > m1['volume_mm3']:
            bigger, smaller = names[0], names[1]
        else:
            bigger, smaller = names[1], names[0]
        text += f"- {bigger} possui maior volume que {smaller}.\n"
        if m0['compactness'] > m1['compactness']:
            text += f"- {names[0]} e mais compacto (mais esferico).\n"
        else:
            text += f"- {names[1]} e mais compacto (mais esferico).\n"
        if m0['eccentricity'] > m1['eccentricity']:
            text += f"- {names[0]} e mais alongado (maior excentricidade).\n"
        else:
            text += f"- {names[1]} e mais alongado (maior excentricidade).\n"
        text += f"- {bigger} tem maior complexidade esqueletica "
        text += f"({all_metrics[bigger]['skeleton_total_length']} voxels vs "
        text += f"{all_metrics[smaller]['skeleton_total_length']} voxels).\n"
        self.txt_metrics.setText(text)
        self.lbl_status.setText("Comparacao concluida.")


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
