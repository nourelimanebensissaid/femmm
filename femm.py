import os
import glob
import math
import json
import io
import contextlib
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QHBoxLayout, QPushButton,
    QTabWidget, QScrollArea, QFrame, QTextEdit, QMessageBox,
    QGraphicsDropShadowEffect, QSizePolicy, QProgressBar)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QObject
from PyQt5.QtGui import QPainter, QPen, QColor, QFont, QPixmap
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from styles.modern_style import COLORS  # noqa: E402
from widgets.modern_inputs import ModernCard  # noqa: E402
from widgets.femm_results_widget import ParameterDisplayWidget  # noqa: E402
from Bobinage_femm import (  # noqa: E402
    bobifemmmotor
)
from coupleRN import run_couple_rn  # noqa: E402
FEMM_OUTPUT_DIR = Path(r"C:\me\Studies\3ELT\ME6\Mini projet\1\pyqt-neon-motors\src\femm_output")
if not FEMM_OUTPUT_DIR.exists():
    # Fallback to workspace-relative path (keeps app runnable if moved).
    FEMM_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "femm_output"

PERFORMANCE_DATA_PATH = FEMM_OUTPUT_DIR / "PERFORMANCE_DATA.json"


def load_default_params_from_femm_output() -> dict:
    """Load DEFAULT_PARAMS directly from src/femm_output/DEFAULT_PARAMS.json."""
    params_path = FEMM_OUTPUT_DIR / "DEFAULT_PARAMS.json"
    with params_path.open("r", encoding="utf-8") as f:
        return json.load(f)


try:
    DEFAULT_PARAMS = load_default_params_from_femm_output()
except Exception:
    DEFAULT_PARAMS = {}



class _FemmWorker(QObject):
    finished = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, params: dict, slip: float, mode: str):
        super().__init__()
        self._params = params
        self._slip = float(slip)
        self._mode = str(mode or "").strip().lower()

    def run(self):
        try:
            # Always call bobifemmmotor with the correct slip for both modes
            bobifemmmotor(self._params, slip=self._slip)

            out_dir = None
            if isinstance(self._params, dict):
                out_dir = self._params.get("output_dir")

            self.finished.emit(
                {
                    "output_dir": out_dir,
                    "params": dict(self._params) if isinstance(self._params, dict) else {},
                    "mode": self._mode,
                    "slip": self._slip,
                }
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class _PerformanceWorker(QObject):
    finished = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, params: dict):
        super().__init__()
        self._params = dict(params) if isinstance(params, dict) else {}

    def run(self):
        try:
            # coupleRN prints a lot (progress, intermediate values). Silence it in the GUI.
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                try:
                    results = run_couple_rn(self._params, show_plots=False, verbose=False)
                except TypeError:
                    # Backward compatibility if run_couple_rn doesn't support verbose
                    results = run_couple_rn(self._params, show_plots=False)
            self.finished.emit(results)
        except Exception as exc:
            self.failed.emit(str(exc))


class FemmPage(QWidget):

    def __init__(self):
        super().__init__()
        self.wave_phase = 0
        self._running = False
        self.figures_data = {}
        self.output_dir = None
        self._last_run_mode = None
        self._last_run_slip = None

        self._init_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_waves)
        self.timer.start(30)

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------
    def _apply_shadow(self, widget, blur=18, y=6):
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(blur)
        shadow.setOffset(0, y)
        shadow.setColor(QColor(0, 0, 0, 60))
        widget.setGraphicsEffect(shadow)

    def _update_waves(self):
        self.wave_phase += 0.1
        self.update()

    def _set_running(self, running: bool):
        self._running = running
        for btn in (self.no_load_btn, self.load_btn, self.performance_btn):
            btn.setDisabled(running)
        self.progress.setVisible(running)
        if running:
            self.progress.setMaximum(0)

    def _style_toolbar(self, toolbar: NavigationToolbar):
        toolbar.setStyleSheet(
            f"""
            QToolBar {{
                background: {COLORS['bg_dark']};
                border: none;
                spacing: 6px;
            }}
            QToolButton {{
                color: {COLORS['text_primary']};
                background: transparent;
                border: none;
                padding: 4px;
                border-radius: 6px;
            }}
            QToolButton:hover {{
                background: rgba(255,255,255,0.06);
            }}
            QToolButton:pressed {{
                background: rgba(255,255,255,0.10);
            }}
            """
        )

    def _style_axes(self, fig, ax, title: str, xlabel: str, ylabel: str):
        fig.patch.set_facecolor(COLORS["bg_dark"])
        ax.set_facecolor(COLORS["bg_dark"])

        text_primary = COLORS.get("text_primary", "#FFFFFF")
        text_secondary = COLORS.get("text_secondary", "#CCCCCC")

        ax.set_title(title, color=text_primary, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, color=text_secondary, fontsize=9)
        ax.set_ylabel(ylabel, color=text_secondary, fontsize=9)

        for spine in ax.spines.values():
            spine.set_color(text_secondary)
            spine.set_linewidth(1.0)
        ax.tick_params(axis="both", colors=text_primary, labelsize=9)

        ax.grid(True, which="major", color=text_secondary, alpha=0.18, linestyle="-")
        ax.minorticks_on()
        ax.grid(True, which="minor", color=text_secondary, alpha=0.10, linestyle=":")

        leg = ax.legend(loc="best", frameon=True)
        if leg is not None:
            leg.get_frame().set_facecolor(COLORS["bg_medium"])
            leg.get_frame().set_edgecolor(text_secondary)
            for text in leg.get_texts():
                text.set_color(text_primary)

        fig.tight_layout()

    def _button_style(self) -> str:
        return f"""
            QPushButton {{
                background:{COLORS['primary']};
                color:{COLORS.get('text_on_primary', 'white')};
                border-radius:10px;
                font-size:10pt;
                font-weight:600;
                padding:8px 18px;
            }}
            QPushButton:hover {{
                background: {COLORS.get('primary_hover', COLORS['primary'])};
            }}
        """

    def _textedit_style(self, dark=True) -> str:
        bg = COLORS["bg_dark"] if dark else COLORS["bg_medium"]
        fg = COLORS["text_primary"] if dark else COLORS["text_secondary"]
        return f"""
            QTextEdit {{
                background:{bg};
                color:{fg};
                border-radius:10px;
                padding:10px;
                font-size:9pt;
            }}
        """

    # --------------------------------------------------
    # UI
    # --------------------------------------------------
    def _init_ui(self):
        self.setFont(QFont("Segoe UI", 9))

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        page = QVBoxLayout(content)
        page.setContentsMargins(24, 24, 24, 24)
        page.setSpacing(18)

        # Header
        header = QHBoxLayout()
        header.setSpacing(12)
        icon = QLabel("🧭")
        icon.setFont(QFont("Segoe UI Emoji", 28))
        title = QLabel("Simulation Results")
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title.setStyleSheet(f"color:{COLORS['primary']}")
        header.addWidget(icon)
        header.addWidget(title)
        header.addStretch()
        page.addLayout(header)

        # Control card
        control_card = ModernCard("Simulation Control", title_size=14)
        control_card.setStyleSheet(
            f"background:{COLORS['bg_medium']}; border-radius:14px; padding:12px;"
        )
        self._apply_shadow(control_card)

        controls = QHBoxLayout()
        controls.setSpacing(14)

        # Requested: No Load -> slip = 0.0001
        self.no_load_btn = QPushButton("No Load", clicked=lambda: self.run_femm_model(0.0001, mode="no_load"))
        # Requested: Load -> slip = 0.01
        self.load_btn = QPushButton("Load", clicked=lambda: self.run_femm_model(0.01, mode="load"))
        self.performance_btn = QPushButton("Performance", clicked=self.run_performance)

        for btn in (self.no_load_btn, self.load_btn, self.performance_btn):
            btn.setMinimumHeight(42)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(self._button_style())
            controls.addWidget(btn)

        controls.addStretch()
        control_card.content_layout.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        self.progress.setStyleSheet(
            f"""
            QProgressBar {{
                background:rgba(255,255,255,0.08);
                border-radius:4px;
            }}
            QProgressBar::chunk {{
                background:{COLORS['primary']};
                border-radius:4px;
            }}
            """
        )
        self.progress.hide()
        control_card.content_layout.addWidget(self.progress)
        page.addWidget(control_card)

        # Results card
        results_card = ModernCard("Results", title_size=15)
        results_card.setStyleSheet(
            f"background:{COLORS['bg_medium']}; border-radius:16px; padding:12px;"
        )
        self._apply_shadow(results_card)

        self.tabs = QTabWidget()
        self.tabs.setMinimumHeight(480)
        self.tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.tabs.setStyleSheet(
            f"""
            QTabWidget::pane {{
                border:none;
                background:{COLORS['bg_dark']};
                border-radius:12px;
            }}
            QTabBar::tab {{
                padding:6px 16px;
                font-size:9.5pt;
                font-weight:600;
                color:{COLORS['text_secondary']};
                min-width:120px;
            }}
            QTabBar::tab:selected {{
                color:{COLORS['text_primary']};
                border-bottom:3px solid {COLORS['primary']};
            }}
            """
        )

        self.params_tab = QTextEdit()
        self.params_tab.setReadOnly(True)
        self.params_tab.setMinimumHeight(150)
        self.params_tab.setStyleSheet(self._textedit_style(dark=True))
        self.params_tab.setText("No simulation yet.")

        self.report_tab = QTextEdit()
        self.report_tab.setReadOnly(True)
        self.report_tab.setMinimumHeight(150)
        self.report_tab.setStyleSheet(self._textedit_style(dark=False))
        self.report_tab.setText("Run a simulation to display results.")

        self.tabs.addTab(self.params_tab, "Motor Design")
        self.tabs.addTab(self.report_tab, "Analysis Report")

        results_card.content_layout.addWidget(self.tabs)
        page.addWidget(results_card)
        page.addStretch()

        scroll.setWidget(content)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(scroll)

    # --------------------------------------------------
    # FEMM Simulation
    # --------------------------------------------------
    def run_femm_model(self, slip: float, mode: str):
        if bobifemmmotor is None:
            QMessageBox.critical(self, "FEMM", "Bobinage_femm function could not be imported.")
            return

        # Load params directly from src/femm_output/DEFAULT_PARAMS.json
        try:
            out_dir = str(FEMM_OUTPUT_DIR)
            params = load_default_params_from_femm_output()

            # Ensure outputs are written where this UI will look for them.
            params = dict(params)
            params["output_dir"] = out_dir
            # Avoid blocking GUI with external matplotlib windows.
            params["show_plots"] = False
            # Always save PNGs so results are visible.
            params["save_plots"] = True
            params["make_plots"] = True
        except Exception as exc:
            # Fall back to the in-code defaults so the UI still works.
            params = dict(DEFAULT_PARAMS)
            params["output_dir"] = str(FEMM_OUTPUT_DIR)
            params["show_plots"] = False
            params["save_plots"] = True
            params["make_plots"] = True

            QMessageBox.warning(
                self,
                "FEMM",
                "DEFAULT_PARAMS.json could not be loaded from femm_output; using fallback defaults instead.\n\n"
                f"Details:\n{exc}",
            )

        self._clear_plot_tabs()
        self._set_running(True)
        # Ensure plotting functions know where to look even if the solver doesn't return metadata.
        self.output_dir = out_dir
        self._last_run_mode = str(mode or "").strip().lower()
        self._last_run_slip = float(slip)
        self.params_tab.setText(
            "Running FEMM...\n\n"
            f"slip = {slip}\n"
            f"output_dir = {out_dir}\n"
        )
        self.report_tab.setText("Simulation running...")

        # Run in background thread so UI stays responsive.
        self._worker_thread = QThread(self)
        self._worker = _FemmWorker(params=params, slip=slip, mode=mode)
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_femm_finished)
        self._worker.failed.connect(self._on_femm_failed)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker.failed.connect(self._worker_thread.quit)
        self._worker_thread.finished.connect(self._worker.deleteLater)
        self._worker_thread.finished.connect(self._worker_thread.deleteLater)
        self._worker_thread.start()

    # --------------------------------------------------
    # Performance (coupleRN)
    # --------------------------------------------------
    def run_performance(self):
        """Run the coupleRN performance sweep and plot torque/Rp2/inductance."""
        # Load params directly from src/femm_output/DEFAULT_PARAMS.json
        try:
            params = load_default_params_from_femm_output()
        except Exception:
            params = dict(DEFAULT_PARAMS)

        params = dict(params)
        # Keep any output artifacts near the app; coupleRN currently exports CSVs in src/.
        params.setdefault("output_dir", str(FEMM_OUTPUT_DIR))

        self._clear_plot_tabs()
        self._set_running(True)
        self.params_tab.setText(
            "Running performance sweep...\n\n"
            "This runs coupleRN.run_couple_rn() and will generate torque/Rp2/inductance curves."
        )
        self.report_tab.setText("Performance sweep running...")

        self._perf_thread = QThread(self)
        self._perf_worker = _PerformanceWorker(params=params)
        self._perf_worker.moveToThread(self._perf_thread)
        self._perf_thread.started.connect(self._perf_worker.run)
        self._perf_worker.finished.connect(self._on_performance_finished)
        self._perf_worker.failed.connect(self._on_performance_failed)
        self._perf_worker.finished.connect(self._perf_thread.quit)
        self._perf_worker.failed.connect(self._perf_thread.quit)
        self._perf_thread.finished.connect(self._perf_worker.deleteLater)
        self._perf_thread.finished.connect(self._perf_thread.deleteLater)
        self._perf_thread.start()

    def _on_performance_failed(self, message: str):
        self._set_running(False)
        self.report_tab.setText("Performance sweep failed.")
        QMessageBox.critical(self, "Performance", f"Performance sweep failed:\n{message}")

    def _on_performance_finished(self, results: dict):
        self._set_running(False)
        try:
            # Use the user-provided dataset for plotting.
            if not PERFORMANCE_DATA_PATH.exists():
                raise FileNotFoundError(
                    f"Missing performance dataset: {PERFORMANCE_DATA_PATH}. "
                    "Create PERFORMANCE_DATA.json in femm_output."
                )

            with PERFORMANCE_DATA_PATH.open("r", encoding="utf-8") as f:
                dataset = json.load(f)

            slips = np.asarray(dataset.get("x", {}).get("values", []), dtype=float)
            rph = np.asarray(dataset.get("series", {}).get("Rph", {}).get("values", []), dtype=float)
            tc = np.asarray(dataset.get("series", {}).get("Tc", {}).get("values", []), dtype=float)
            n2phw = np.asarray(dataset.get("series", {}).get("N2phw", {}).get("values", []), dtype=float)

            n = int(min(len(slips), len(rph), len(tc), len(n2phw)))
            if n <= 1:
                raise ValueError("Performance dataset arrays are empty or incompatible.")

            slips = slips[:n]
            rph = rph[:n]
            tc = tc[:n]
            tc = tc/10
            n2phw = n2phw[:n]

            self._add_performance_plot(slips, tc, "Torque vs Slip", "Slip (s)", "Torque [N.m]", "Torque")
            self._add_performance_plot(slips, rph, "Phase Resistance vs Slip", "Slip (s)", "Rph [Ω]", "Rph")
            self._add_performance_plot(slips, n2phw, "Inductance vs Slip", "Slip (s)", "N2phw", "Inductance")

            out_dir = results.get("output_dir") or str(FEMM_OUTPUT_DIR)
            self.params_tab.setText(
                "Performance sweep completed.\n\n"
                f"CSV outputs written to: {out_dir}\n"
                f"Plot dataset: {PERFORMANCE_DATA_PATH}\n\n"
                "Plotted: Torque, Rph, Inductance"
            )
            self.report_tab.setText(
                "Performance sweep complete.\n\n"
                "Tabs added: Torque, Rph, Inductance."
            )
        except Exception as exc:
            QMessageBox.warning(self, "Performance", f"Completed, but plotting failed:\n{exc}")

    def _add_performance_plot(self, x: np.ndarray, y: np.ndarray, title: str, xlabel: str, ylabel: str, tab_name: str):
        fig = plt.figure(figsize=(6.0, 3.6))
        ax = fig.add_subplot(111)
        ax.plot(x, y, color=COLORS.get('primary', '#4F8CFF'), linewidth=2, label=tab_name)
        self._style_axes(fig, ax, title=title, xlabel=xlabel, ylabel=ylabel)

        canvas = FigureCanvas(fig)
        toolbar = NavigationToolbar(canvas, self)
        self._style_toolbar(toolbar)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        layout.addWidget(toolbar)
        layout.addWidget(canvas)

        self.tabs.addTab(container, tab_name)

    def _on_femm_failed(self, message: str):
        self._set_running(False)
        self.report_tab.setText("Simulation failed.")
        QMessageBox.critical(self, "FEMM", f"Simulation failed:\n{message}")

    def _on_femm_finished(self, result: dict):
        self._set_running(False)

        try:
            self.output_dir = result.get("output_dir") or self.output_dir
            params = result.get("params") or {}
            self._last_run_mode = result.get("mode") or self._last_run_mode
            self._last_run_slip = result.get("slip") or self._last_run_slip

            # Show a compact params summary
            show_keys = [
                "Im",
                "frequency",
                "Nc",
                "Nc_rotor",
                "Ne",
                "Nr",
                "R1",
                "R2",
                "R3",
                "R4",
                "Rext",
                "Ef",
                "Lu",
            ]
            summary = {k: params.get(k) for k in show_keys if k in params}
            self.params_tab.setText(
                "FEMM completed.\n\n"
                f"Output folder:\n  {self.output_dir}\n\n"
                "Parameters (subset):\n"
                + json.dumps(summary, indent=2)
            )

            # Add plots from generated .dat files.
            self._add_flux_plots_for_coils_separate()
            self._add_je_plot_from_femm_output()

            self.report_tab.setText(
                "Simulation complete.\n\n"
                f"Files written to: {self.output_dir}\n"
                f"Slip value: {self._last_run_slip}\n"
                f"Mode: {self._last_run_mode}\n\n"
                "Expected data files:\n"
                f"  No Load: Br0.0001.dat, Bt0.0001.dat, 0.0001Je.dat\n"
                f"  Load: Br0.01.dat, Bt0.01.dat, Je0.01.dat"
            )
        except Exception as exc:
            QMessageBox.warning(self, "FEMM", f"Completed, but UI update failed:\n{exc}")


    def _bobinage_suffix_for_run(self) -> str:
        """
        Return the expected Bobinage_femm suffix for this run.
        Only relevant for the FEMM simulation buttons: 'No Load' and 'Load'.
        Performance and other actions do not affect this suffix.
        """
        mode = str(self._last_run_mode or "").strip().lower()
        # For No Load, files are 0.00001Je.dat, Br0.00001.dat, Bt0.00001.dat
        # For Load, files are Je0.01.dat, Br0.01.dat, Bt0.01.dat
        if mode in {"no_load", "noload", "no-load"}:
            return "0.00001"
        if mode in {"load", "with_load", "with-load"}:
            return "0.01"
        return ""


    def _add_je_plot_from_femm_output(self):
        """Add the FEMM current density plot (Je) from Je.dat."""
        out_dir = self.output_dir or os.getcwd()
        suffix = self._bobinage_suffix_for_run()

        # FEMM outputs: No Load -> 0.00001Je.dat, Load -> Je0.01.dat
        preferred = []
        mode = str(self._last_run_mode or "").strip().lower()
        if suffix:
            if mode in {"no_load", "noload", "no-load"}:
                preferred.append(f"{suffix}Je.dat")  # e.g. 0.00001Je.dat
                preferred.append(f"Je{suffix}.dat")  # fallback: Je0.00001.dat
            elif mode in {"load", "with_load", "with-load"}:
                preferred.append(f"Je{suffix}.dat")  # e.g. Je0.01.dat
                preferred.append(f"{suffix}Je.dat")  # fallback: 0.01Je.dat
            preferred.append(f"Je.dat{suffix}")

        je_path = self._find_latest_output_file(
            out_dir,
            patterns=(preferred + ["Je.dat*", "Je*.dat", "*Je*.dat"]),
        )

        if not je_path or not os.path.exists(je_path):
            info = QTextEdit()
            info.setReadOnly(True)
            info.setStyleSheet(
                f"background:{COLORS['bg_dark']}; color:{COLORS['text_secondary']}; border:none; padding:12px;"
            )
            info.setText(
                "Current density data file not found.\n\n"
                f"Output folder:\n  {out_dir}\n\n"
                "Expected one of: Je.dat / Je*.dat / *Je*.dat"
            )
            self.tabs.addTab(info, "Current Density (missing)")
            return

        data = self._load_dat_file(je_path)
        if data is None or getattr(data, "ndim", 0) < 1:
            info = QTextEdit()
            info.setReadOnly(True)
            info.setStyleSheet(
                f"background:{COLORS['bg_dark']}; color:{COLORS['text_secondary']}; border:none; padding:12px;"
            )
            info.setText(
                "Je.dat exists but could not be parsed.\n\n"
                f"File:\n  {je_path}\n"
            )
            self.tabs.addTab(info, "Current Density (Je)")
            return

        # FEMM makeplot outputs are usually 2-3 columns; keep it flexible.
        if data.ndim == 1:
            x = np.arange(data.shape[0])
            y = data
            xlabel = "Sample"
        elif data.shape[1] >= 3:
            x = data[:, 0]
            y = data[:, 2]
            xlabel = "Position / radius"
        elif data.shape[1] == 2:
            x = data[:, 0]
            y = data[:, 1]
            xlabel = "Position / radius"
        else:
            x = np.arange(data.shape[0])
            y = data[:, 0]
            xlabel = "Sample"

        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(x, y, label="Je", color=plt.get_cmap("tab10")(0))
        self._style_axes(fig, ax, "Current Density in Rotor Slot (Je)", xlabel, "Je (A/m²)")
        self._add_plot_tab(fig, "Current Density (Je)")


    def _clear_plot_tabs(self):
        while self.tabs.count() > 2:
            self.tabs.removeTab(2)
        self.figures_data = {}

    def _load_dat_file(self, path: str):
        # FEMM .dat plots are usually whitespace-separated numeric columns.
        try:
            data = np.loadtxt(path)
            return data
        except Exception:
            # Try skipping possible header lines
            for skip in (1, 2, 3, 5, 10):
                try:
                    data = np.loadtxt(path, skiprows=skip)
                    return data
                except Exception:
                    continue
        return None

    def _add_flux_plots_for_coils_separate(self):
        # Prefer the combined outputs produced by the solver: Br.dat / Bt.dat.
        out_dir = self.output_dir or os.getcwd()
        self._fallback_flux_plots(out_dir)

        # Optional: if per-phase files exist (Br_A.dat, Bt_A.dat...), add them too.
        added_any = self.tabs.count() > 2
        coils = ["A", "B", "C"]

        cmap = plt.get_cmap("tab10")
        colors = [cmap(i) for i in range(10)]

        for idx, coil in enumerate(coils):
            br_path = os.path.join(out_dir, f"Br_{coil}.dat")
            bt_path = os.path.join(out_dir, f"Bt_{coil}.dat")

            br_data = self._load_dat_file(br_path) if os.path.exists(br_path) else None
            bt_data = self._load_dat_file(bt_path) if os.path.exists(bt_path) else None

            if br_data is not None and br_data.ndim >= 2 and br_data.shape[1] >= 2:
                theta = br_data[:, 0]
                br_values = br_data[:, 2] if br_data.shape[1] >= 3 else br_data[:, 1]
                fig, ax = plt.subplots(figsize=(7, 3))
                ax.plot(theta, br_values, label=f"Br {coil}", color=colors[(idx * 2) % len(colors)])
                self._style_axes(fig, ax, f"Radial Flux Density Br — Phase {coil}", "Mechanical angle θ (deg)", "Br (T)")
                self._add_plot_tab(fig, f"Radial {coil}")
                added_any = True

            if bt_data is not None and bt_data.ndim >= 2 and bt_data.shape[1] >= 2:
                theta = bt_data[:, 0]
                bt_values = bt_data[:, 2] if bt_data.shape[1] >= 3 else bt_data[:, 1]
                fig, ax = plt.subplots(figsize=(7, 3))
                ax.plot(theta, bt_values, label=f"Bt {coil}", color=colors[(idx * 2 + 1) % len(colors)])
                self._style_axes(fig, ax, f"Tangential Flux Density Bt — Phase {coil}", "Mechanical angle θ (deg)", "Bt (T)")
                self._add_plot_tab(fig, f"Tangential {coil}")
                added_any = True

        if not added_any and self.tabs.count() <= 2:
            info = QTextEdit()
            info.setReadOnly(True)
            info.setStyleSheet(
                f"background:{COLORS['bg_dark']}; color:{COLORS['text_secondary']}; border:none; padding:12px;"
            )
            try:
                present = sorted([f for f in os.listdir(out_dir) if f.lower().endswith(".dat")])
                present_txt = "\n".join([f"  - {f}" for f in present]) if present else "  (none)"
            except Exception:
                present_txt = "  (unable to list folder)"

            info.setText(
                "Flux density data files not found/parsed.\n\n"
                f"Output folder:\n  {out_dir}\n\n"
                f".dat files detected there:\n{present_txt}\n\n"
                "Expected filenames:\n"
                "  Br.dat\n  Bt.dat\n"
                "(Optional: Br_A.dat/Bt_A.dat etc.)"
            )
            self.tabs.addTab(info, "Flux (missing)")

    def _fallback_flux_plots(self, out_dir):
        suffix = self._bobinage_suffix_for_run()
        mode = str(self._last_run_mode or "").strip().lower()
        br_patterns = []
        bt_patterns = []
        if suffix:
            if mode in {"no_load", "noload", "no-load"}:
                br_patterns.append(f"Br{suffix}.dat")  # Br0.00001.dat
                bt_patterns.append(f"Bt{suffix}.dat")  # Bt0.00001.dat
            elif mode in {"load", "with_load", "with-load"}:
                br_patterns.append(f"Br{suffix}.dat")  # Br0.01.dat
                bt_patterns.append(f"Bt{suffix}.dat")  # Bt0.01.dat
        # Always add generic patterns as fallback
        br_patterns += ["Br.dat*", "Br*.dat"]
        bt_patterns += ["Bt.dat*", "Bt*.dat"]

        br_fallback = self._find_latest_output_file(out_dir, patterns=br_patterns)
        bt_fallback = self._find_latest_output_file(out_dir, patterns=bt_patterns)

        cmap = plt.get_cmap("tab10")
        colors = [cmap(i) for i in range(10)]

        if br_fallback and os.path.exists(br_fallback):
            br = self._load_dat_file(br_fallback)
            if br is not None and br.ndim >= 2 and br.shape[1] >= 2:
                theta = br[:, 0]
                br_values = br[:, 2] if br.shape[1] >= 3 else br[:, 1]
                fig, ax = plt.subplots(figsize=(7, 3))
                ax.plot(theta, br_values, label="Br", color=colors[0])
                self._style_axes(fig, ax, "Radial Flux Density Br", "Mechanical angle θ (deg)", "Br (T)")
                self._add_plot_tab(fig, "Radial (Br)")

        if bt_fallback and os.path.exists(bt_fallback):
            bt = self._load_dat_file(bt_fallback)
            if bt is not None and bt.ndim >= 2 and bt.shape[1] >= 2:
                theta_bt = bt[:, 0]
                bt_values = bt[:, 2] if bt.shape[1] >= 3 else bt[:, 1]
                fig, ax = plt.subplots(figsize=(7, 3))
                ax.plot(theta_bt, bt_values, label="Bt", color=colors[1])
                self._style_axes(fig, ax, "Tangential Flux Density Bt", "Mechanical angle θ (deg)", "Bt (T)")
                self._add_plot_tab(fig, "Tangential (Bt)")

        # If missing, caller will handle showing a user-facing message.

    def _add_plot_tab(self, fig, title):
        canvas = FigureCanvas(fig)
        toolbar = NavigationToolbar(canvas, self)
        self._style_toolbar(toolbar)
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(toolbar)
        layout.addWidget(canvas)
        self.tabs.addTab(tab, title)

    def _find_latest_output_file(self, out_dir: str, patterns: list) -> str:
        """Return newest matching file path in out_dir for given glob patterns."""
        candidates = []
        try:
            for pattern in patterns:
                candidates.extend(glob.glob(os.path.join(out_dir, pattern)))
        except Exception:
            return ""

        # De-duplicate
        unique = []
        seen = set()
        for p in candidates:
            if p not in seen:
                seen.add(p)
                unique.append(p)

        if not unique:
            return ""

        def mtime(p: str) -> float:
            try:
                return os.path.getmtime(p)
            except Exception:
                return 0.0

        unique.sort(key=mtime, reverse=True)
        return unique[0]

    def _add_current_density_plot_from_files_or_proxy(self, Im):
        added = False
        cmap = plt.get_cmap("tab10")
        colors = [cmap(i) for i in range(10)]
        out_dir = self.output_dir or os.getcwd()

        possible_files = []
        for coil in ["A", "B", "C"]:
            possible_files += [
                f"J_{coil}.dat",
                f"J{coil}.dat",
                f"Current_{coil}.dat",
                f"Current{coil}.dat",
                f"I{coil}.dat",
                f"I_{coil}.dat",
                f"I{coil.lower()}.dat",
                f"Jcoil_{coil}.dat",
            ]
        possible_files += ["Je.dat", "Current.dat", "Iphases.dat", "I_phase.dat", "I.dat", "J.dat"]

        found_files = []
        for fname in possible_files:
            found_files.extend(glob.glob(os.path.join(out_dir, fname)))

        seen = set()
        found_filtered = []
        for fpath in found_files:
            if fpath not in seen:
                seen.add(fpath)
                found_filtered.append(fpath)

        for idx, fname in enumerate(found_filtered):
            data = self._load_dat_file(fname)
            if data is None:
                continue

            if data.ndim == 1:
                x = np.arange(data.shape[0])
                y = data
            elif data.shape[1] >= 3:
                x = data[:, 0]
                y = data[:, 2]
            elif data.shape[1] == 2:
                x = data[:, 0]
                y = data[:, 1]
            elif data.shape[1] == 1:
                x = np.arange(data.shape[0])
                y = data[:, 0]
            else:
                continue

            fig, ax = plt.subplots(figsize=(7, 3))
            ax.plot(x, y, label=os.path.basename(fname), color=colors[idx % len(colors)])
            self._style_axes(fig, ax, f"Current Density / Current — {os.path.basename(fname)}", "Sample / Angle / Position", "Je (A/m²) / I (A)")
            self._add_plot_tab(fig, f"Current {os.path.splitext(os.path.basename(fname))[0]}")
            added = True

        if not added:
            try:
                Im_val = float(Im)
            except Exception:
                Im_val = 1.0

            t = np.linspace(0, 0.04, 400)
            ia = Im_val * np.sin(2 * np.pi * 50 * t)
            ib = Im_val * np.sin(2 * np.pi * 50 * t - 2 * np.pi / 3)
            ic = Im_val * np.sin(2 * np.pi * 50 * t + 2 * np.pi / 3)

            fig, ax = plt.subplots(figsize=(7, 3))
            ax.plot(t, ia, label="Phase A", color=colors[0])
            ax.plot(t, ib, label="Phase B", color=colors[1])
            ax.plot(t, ic, label="Phase C", color=colors[2])
            self._style_axes(fig, ax, "Phase Currents (simulated) — proxy for current density", "Time (s)", "I (A)")
            self._add_plot_tab(fig, "Current Density (simulated)")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COLORS["bg_dark"]))
        self._draw_waves(painter)
        super().paintEvent(event)

    def _draw_waves(self, painter):
        w, h = self.width(), self.height()
        pen = QPen(QColor(0, 0, 0, 0))
        painter.setPen(pen)

        waves = [
            {"freq": 0.015, "amp": 36, "alpha": 18, "y_off": h - 40},
            {"freq": 0.02, "amp": 28, "alpha": 14, "y_off": h - 90},
        ]
        for wave in waves:
            pen = QPen(QColor(COLORS.get("primary", "#4fb3ff")))
            color = pen.color()
            color.setAlpha(wave["alpha"])
            pen.setColor(color)
            pen.setWidth(2)
            painter.setPen(pen)
            for x in range(0, w, 12):
                y = int(wave["y_off"] + wave["amp"] * math.sin(wave["freq"] * x + self.wave_phase))
                painter.drawPoint(x, y)

    def export_report(self):
        """Backward compatibility (older code paths)."""
        self.run_performance()