# -*- coding: utf-8 -*-
"""Tkinter workbench for viewing DClsEcho datasets and starting training."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import threading
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Mapping

import matplotlib

matplotlib.use("TkAgg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np

try:
    from .dataset import (
        DEFAULT_META_FEATURE_NAMES,
        META_FEATURE_NAMES,
        RadarSample,
        canonical_label,
        load_records,
    )
    from .infer import aggregate_track_results, infer_records, load_checkpoint
    from .model import RadarThreeBranchNet
    from .target_types import format_target_type
    from .train import TrainConfig, resolve_device, train as train_model
except ImportError:
    from dataset import (  # type: ignore
        DEFAULT_META_FEATURE_NAMES,
        META_FEATURE_NAMES,
        RadarSample,
        canonical_label,
        load_records,
    )
    from infer import aggregate_track_results, infer_records, load_checkpoint  # type: ignore
    from model import RadarThreeBranchNet  # type: ignore
    from target_types import format_target_type  # type: ignore
    from train import TrainConfig, resolve_device, train as train_model  # type: ignore


META_DESCRIPTIONS = {
    "log_range_m": "距离 log1p(range_m)",
    "log_pw_us": "脉宽 log1p(pw_us)",
    "log_prt_us": "PRT log1p(prt_us)",
    "log_prt_nbr": "脉冲数 log1p(prt_nbr)",
    "duty": "占空比 pw/prt",
    "log_time_bandwidth": "时宽带宽积 log1p(pw*band)",
    "log_mtd_energy": "MTD 能量 log1p(mean(x^2))",
    "pc_spectrum_db_mean": "PC 频谱 dB 均值 mean(20log10(|FFT(I+jQ)|))",
    "log_pc_len": "PC payload 长度 log1p(len)",
}

APP_BG = "#eef3f7"
PANEL_BG = "#ffffff"
PANEL_ALT = "#f7fafc"
TEXT_BG = "#fbfdff"
TEXT_FG = "#243447"
MUTED_FG = "#667085"
ACCENT = "#1f6f8b"
ACCENT_DARK = "#155b73"
ACCENT_SOFT = "#d9edf5"
BORDER = "#cbd8e3"
SUCCESS = "#237a57"
TREE_PREVIEW_LIMIT = 5000


def _default_checkpoint_path() -> str:
    candidate = Path(__file__).resolve().parent / "runs" / "gui_train" / "best.pth"
    return str(candidate) if candidate.exists() else ""


def _default_recorded_echo_path() -> str:
    root = Path(__file__).resolve().parent
    preferred = root / "识别核保存航迹_2026_07_27_15_12_59.db"
    if preferred.exists():
        return str(preferred)
    matches = sorted(root.glob("识别核保存航迹_*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
    return str(matches[0]) if matches else ""


def _format_optional_int(value: Any) -> str:
    return "" if value is None else str(value)


def _format_percent(value: Any) -> str:
    try:
        return f"{float(value) * 100.0:.2f}%"
    except (TypeError, ValueError):
        return ""


def _format_range_span(item: dict[str, Any]) -> str:
    min_value = item.get("range_min_m")
    max_value = item.get("range_max_m")
    mean_value = item.get("range_mean_m")
    if min_value is None or max_value is None:
        value = item.get("range_m")
        return "" if value is None else f"{float(value):.1f}"
    return f"{float(min_value):.1f}-{float(max_value):.1f} / 均值 {float(mean_value):.1f}"


def _format_probability_list(probabilities: Mapping[str, float], limit: int | None = None) -> str:
    rows = sorted(probabilities.items(), key=lambda item: float(item[1]), reverse=True)
    if limit is not None:
        rows = rows[:limit]
    return ", ".join(f"{_display_label(label)}: {float(prob) * 100.0:.2f}%" for label, prob in rows)


def _split_sample_id(sample_id: str) -> str:
    if "#" not in sample_id:
        return sample_id
    return sample_id.rsplit("#", 1)[1]


def _display_label(label: Any) -> str:
    return format_target_type(canonical_label(label), show_code=True)


def _format_distance_edge(value: float) -> str:
    if abs(value - round(value)) < 1.0e-6:
        return str(int(round(value)))
    return f"{value:.1f}"


def _format_range_bin(start: float, width: float) -> str:
    end = start + width
    return f"{_format_distance_edge(start)}-{_format_distance_edge(end)}"


def _range_distribution(
    records: list[RadarSample],
    bin_width_m: float,
) -> tuple[list[str], list[tuple[float, str, int, dict[str, int]]], int, tuple[float, float] | None]:
    valid: list[tuple[float, str]] = []
    for rec in records:
        distance = float(rec.range_m)
        if not np.isfinite(distance):
            continue
        valid.append((distance, _display_label(rec.label)))

    if not valid:
        return [], [], 0, None

    label_counts = Counter(label for _, label in valid)
    labels = [label for label, _count in label_counts.most_common()]
    bins: dict[int, Counter[str]] = {}
    for distance, label in valid:
        bin_index = int(np.floor(distance / bin_width_m))
        bins.setdefault(bin_index, Counter())[label] += 1

    rows: list[tuple[float, str, int, dict[str, int]]] = []
    for bin_index in sorted(bins):
        start = float(bin_index) * bin_width_m
        counts = dict(bins[bin_index])
        total = int(sum(counts.values()))
        rows.append((start, _format_range_bin(start, bin_width_m), total, counts))

    distances = [distance for distance, _label in valid]
    return labels, rows, len(valid), (float(min(distances)), float(max(distances)))


def _reshape_echo(raw: Any, row: int, col: int, ch: int) -> tuple[np.ndarray, str]:
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    row = max(0, int(row))
    col = max(0, int(col))
    ch = max(1, int(ch))
    expected = row * col * ch
    if arr.size == 0:
        return np.zeros((0, ch), dtype=np.float32), "empty"
    if expected > 0 and arr.size == expected:
        return arr.reshape(row * col, ch), "ok"

    sample_count = int(arr.size) // ch
    if sample_count > 0:
        used = sample_count * ch
        return arr[:used].reshape(sample_count, ch), f"size_mismatch_used_{used}_of_{arr.size}"
    return arr.reshape(-1, 1), f"size_mismatch_raw_{arr.size}"


def _series_abs(data: np.ndarray) -> np.ndarray:
    if data.size == 0:
        return np.asarray([], dtype=np.float32)
    if data.shape[1] >= 2:
        return np.sqrt(np.square(data[:, 0]) + np.square(data[:, 1]))
    return np.abs(data[:, 0])


def _fft_spectrum(data: np.ndarray, prt_us: float) -> tuple[np.ndarray, np.ndarray, str, str]:
    if data.size == 0:
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32), "empty", "frequency (Hz)"

    if data.shape[1] < 2:
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32), "need two channels", "frequency (Hz)"

    signal = data[:, 0].astype(np.float32) + 1j * data[:, 1].astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft(signal))
    if prt_us > 0:
        sample_interval_s = float(prt_us) * 1.0e-6
        bins = np.fft.fftshift(np.fft.fftfreq(signal.size, d=sample_interval_s))
        mode = f"complex IQ FFT + fftshift, PRF={1.0 / sample_interval_s:.3f} Hz"
        x_label = "frequency (Hz)"
    else:
        bins = np.fft.fftshift(np.fft.fftfreq(signal.size) * signal.size)
        mode = "complex IQ FFT + fftshift, missing prt_us"
        x_label = "frequency bin"
    magnitude = (20.0 * np.log10(np.maximum(np.abs(spectrum), 1.0e-12))).astype(np.float32)
    return bins.astype(np.float32), magnitude, mode, x_label


def _format_dim(row: int, col: int, ch: int) -> str:
    return f"[{int(row)}, {int(col)}, {int(ch)}]"


def _record_info(rec: RadarSample, index: int, total: int) -> str:
    prf_hz = 1.0e6 / rec.prt_us if rec.prt_us > 0 else 0.0
    duty = rec.pw_us / rec.prt_us if rec.prt_us > 0 else 0.0
    return "\n".join(
        [
            f"点迹序号: {index + 1} / {total}",
            f"sample_id: {rec.sample_id}",
            f"label/type: {_display_label(rec.label)}",
            f"range: {rec.range_m:.3f} m",
            f"pw: {rec.pw_us:.3f} us",
            f"prt: {rec.prt_us:.3f} us",
            f"prt_nbr: {rec.prt_nbr:.0f}",
            f"prf: {prf_hz:.3f} Hz",
            f"duty: {duty:.6f}",
            f"pluse_band: {rec.pluse_band:.3f} MHz",
            f"sample_freq: {rec.sample_freq:.3f} MHz",
            f"mtd_dim: {_format_dim(rec.mtd_row, rec.mtd_col, rec.mtd_ch)}",
            f"mtd_echo length: {len(rec.mtd_echo)}",
            f"pc_dim: {_format_dim(rec.pc_row, rec.pc_col, rec.pc_ch)}",
            f"pc_echo length: {len(rec.pc_echo)}",
            "",
            "显示说明:",
            "上图: mtd_dim 对应 payload，通常为 [1, 129, 2] 的双通道数据。",
            "下图: pc_dim 对应 pc_echo payload；若当前数据库未录取 pc_echo，则显示空图标注。",
        ]
    )


class TkLogWriter:
    def __init__(self, app: "EchoDatasetViewer") -> None:
        self.app = app

    def write(self, text: str) -> int:
        if text:
            try:
                self.app.after(0, self.app._append_train_log, text)
            except tk.TclError:
                pass
        return len(text)

    def flush(self) -> None:
        return None


class EchoDatasetViewer(tk.Tk):
    def __init__(self, initial_path: str = "") -> None:
        super().__init__()
        self.title("DClsEcho 数据集查看与训练工作台")
        self.geometry("1680x980")
        self.minsize(1360, 820)
        self.configure(bg=APP_BG)

        self.records: list[RadarSample] = []
        self.current_index = -1
        self.load_thread: threading.Thread | None = None
        self.train_thread: threading.Thread | None = None
        self.infer_thread: threading.Thread | None = None
        self.infer_busy = False
        self.infer_model: Any | None = None
        self.infer_device: Any | None = None
        self.infer_device_name = ""
        self.infer_id_to_label: dict[int, str] = {}
        self.infer_meta_feature_names: list[str] | None = None
        self.infer_checkpoint_path = ""
        self.infer_data_path = ""
        self.infer_records: list[RadarSample] = []
        self.infer_results: list[dict[str, Any]] = []
        self.infer_track_results: list[dict[str, Any]] = []
        self._infer_echo_index_by_iid: dict[str, int] = {}
        self._infer_track_index_by_iid: dict[str, int] = {}

        default_out = Path(__file__).resolve().parent / "runs" / "gui_train"
        default_checkpoint = _default_checkpoint_path()
        default_recorded_echo = _default_recorded_echo_path()
        self.path_var = tk.StringVar(value=initial_path)
        self.status_var = tk.StringVar(value="请选择数据集目录、split 目录或 .db/.sqlite/.npz 文件")
        self.index_var = tk.StringVar(value="1")
        self.summary_var = tk.StringVar(value="未加载")
        self.range_bin_width_var = tk.StringVar(value="100")
        self.range_stats_var = tk.StringVar(value="未加载")
        self.no_label_var = tk.BooleanVar(value=False)

        self.train_data_var = tk.StringVar(value="")
        self.val_data_var = tk.StringVar(value="")
        self.test_data_var = tk.StringVar(value="")
        self.out_dir_var = tk.StringVar(value=str(default_out))
        self.epochs_var = tk.IntVar(value=30)
        self.batch_size_var = tk.IntVar(value=32)
        self.lr_var = tk.StringVar(value="0.001")
        self.weight_decay_var = tk.StringVar(value="0.0001")
        self.dropout_var = tk.StringVar(value="0.2")
        self.train_distance_bin_width_var = tk.StringVar(value="100")
        self.device_var = tk.StringVar(value="auto")
        self.class_weight_var = tk.BooleanVar(value=True)
        self.meta_vars = {
            name: tk.BooleanVar(value=name in DEFAULT_META_FEATURE_NAMES)
            for name in META_FEATURE_NAMES
        }
        self.infer_checkpoint_var = tk.StringVar(value=default_checkpoint)
        self.infer_data_var = tk.StringVar(value=default_recorded_echo or initial_path)
        self.infer_device_var = tk.StringVar(value="auto")
        self.infer_batch_size_var = tk.IntVar(value=32)
        self.infer_weight_status_var = tk.StringVar(
            value="已找到默认权重，点击“加载权重”" if default_checkpoint else "未加载权重"
        )
        self.infer_data_status_var = tk.StringVar(
            value="已找到录制回波，点击“加载录制回波”" if (default_recorded_echo or initial_path) else "未加载回波数据"
        )
        self.infer_status_var = tk.StringVar(value="先加载权重和录制回波数据")
        self.infer_summary_var = tk.StringVar(value="尚未识别")

        self._setup_theme()
        self._build_widgets()
        self._update_model_preview()
        self._update_inference_start_state()
        if initial_path:
            self.after(200, self.load_dataset)

    def _setup_theme(self) -> None:
        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass

        default_font = ("Microsoft YaHei UI", 9)
        heading_font = ("Microsoft YaHei UI", 10, "bold")
        title_font = ("Microsoft YaHei UI", 18, "bold")
        subtitle_font = ("Microsoft YaHei UI", 10)

        self.option_add("*Font", default_font)
        self.option_add("*tearOff", False)
        self.option_add("*takeFocus", "0")

        self.style.configure(".", font=default_font, background=APP_BG, foreground=TEXT_FG)
        self.style.configure("App.TFrame", background=APP_BG)
        self.style.configure("Panel.TFrame", background=PANEL_BG)
        self.style.configure("Header.TFrame", background=ACCENT)
        self.style.configure("HeaderTitle.TLabel", background=ACCENT, foreground="#ffffff", font=title_font)
        self.style.configure("HeaderSub.TLabel", background=ACCENT, foreground="#d6eef6", font=subtitle_font)
        self.style.configure("TLabel", background=PANEL_BG, foreground=TEXT_FG)
        self.style.configure("Panel.TLabel", background=PANEL_BG, foreground=TEXT_FG)
        self.style.configure("Muted.TLabel", background=PANEL_BG, foreground=MUTED_FG)
        self.style.configure("Status.TLabel", background="#dfeaf1", foreground="#314355")
        self.style.configure("TCheckbutton", background=PANEL_BG, foreground=TEXT_FG)
        self.style.map("TCheckbutton", background=[("active", PANEL_BG)], foreground=[("disabled", "#98a2b3")])
        self._setup_checkmark_indicator()
        self.style.configure(
            "TLabelframe",
            background=PANEL_BG,
            bordercolor=BORDER,
            relief="solid",
        )
        self.style.configure(
            "TLabelframe.Label",
            background=PANEL_BG,
            foreground=ACCENT_DARK,
            font=heading_font,
        )
        self.style.configure(
            "TNotebook",
            background=APP_BG,
            borderwidth=0,
            tabmargins=(2, 4, 2, 0),
        )
        self.style.configure(
            "TNotebook.Tab",
            padding=(18, 9),
            background="#d7e4ec",
            foreground="#405466",
            font=heading_font,
        )
        self.style.map(
            "TNotebook.Tab",
            background=[("selected", PANEL_BG), ("active", "#e7f1f6")],
            foreground=[("selected", ACCENT_DARK), ("active", ACCENT_DARK)],
        )
        self.style.configure(
            "TButton",
            padding=(10, 5),
            background="#e7eef4",
            foreground=TEXT_FG,
            bordercolor=BORDER,
            focusthickness=0,
            focuscolor="#e7eef4",
        )
        self.style.map(
            "TButton",
            background=[("active", "#dce9f1"), ("disabled", "#eef2f5")],
            foreground=[("disabled", "#98a2b3")],
        )
        self.style.configure(
            "Accent.TButton",
            background=ACCENT,
            foreground="#ffffff",
            bordercolor=ACCENT_DARK,
            font=heading_font,
        )
        self.style.map(
            "Accent.TButton",
            background=[("active", ACCENT_DARK), ("disabled", "#9bbac7")],
            foreground=[("disabled", "#edf6fa")],
        )
        self.style.configure(
            "Success.TButton",
            background=SUCCESS,
            foreground="#ffffff",
            bordercolor="#1d6548",
            font=heading_font,
        )
        self.style.map("Success.TButton", background=[("active", "#1d6548")])
        self.style.configure(
            "TEntry",
            fieldbackground=TEXT_BG,
            foreground=TEXT_FG,
            bordercolor=BORDER,
            lightcolor=ACCENT_SOFT,
            darkcolor=BORDER,
            padding=(4, 2),
        )
        self.style.configure(
            "TCombobox",
            fieldbackground=TEXT_BG,
            foreground=TEXT_FG,
            bordercolor=BORDER,
            arrowcolor=ACCENT_DARK,
        )
        self.style.configure(
            "Treeview",
            background=TEXT_BG,
            fieldbackground=TEXT_BG,
            foreground=TEXT_FG,
            rowheight=28,
            bordercolor=BORDER,
            borderwidth=1,
        )
        self.style.configure(
            "Treeview.Heading",
            background="#dfeaf1",
            foreground=ACCENT_DARK,
            font=heading_font,
            relief="flat",
        )
        self.style.map(
            "Treeview",
            background=[("selected", ACCENT)],
            foreground=[("selected", "#ffffff")],
        )
        self._remove_button_focus_layout()
        self._remove_notebook_focus_layout()

    def _setup_checkmark_indicator(self) -> None:
        self._check_images = {
            "off": self._make_checkbox_image(False, False),
            "on": self._make_checkbox_image(True, False),
            "off_disabled": self._make_checkbox_image(False, True),
            "on_disabled": self._make_checkbox_image(True, True),
        }
        element = "Checkmark.indicator"
        try:
            self.style.element_create(
                element,
                "image",
                self._check_images["off"],
                ("selected", "disabled", self._check_images["on_disabled"]),
                ("disabled", self._check_images["off_disabled"]),
                ("selected", self._check_images["on"]),
                border=0,
                sticky="",
            )
        except tk.TclError:
            pass
        self.style.layout(
            "Checkmark.TCheckbutton",
            [
                (
                    "Checkbutton.padding",
                    {
                        "sticky": "nswe",
                        "children": [
                            (element, {"side": "left", "sticky": ""}),
                            ("Checkbutton.label", {"side": "left", "sticky": "w"}),
                        ],
                    },
                )
            ],
        )
        self.style.configure("Checkmark.TCheckbutton", background=PANEL_BG, foreground=TEXT_FG)
        self.style.map(
            "Checkmark.TCheckbutton",
            background=[("active", PANEL_BG), ("disabled", PANEL_BG)],
            foreground=[("disabled", "#98a2b3")],
        )

    @staticmethod
    def _make_checkbox_image(checked: bool, disabled: bool) -> tk.PhotoImage:
        size = 18
        image = tk.PhotoImage(width=size, height=size)
        bg = PANEL_BG
        fill = "#ffffff" if not disabled else "#eef2f5"
        border = BORDER if not disabled else "#d7dee6"
        mark = ACCENT if not disabled else "#9aa8b5"
        image.put(bg, to=(0, 0, size, size))
        image.put(fill, to=(2, 2, size - 2, size - 2))
        image.put(border, to=(2, 2, size - 2, 3))
        image.put(border, to=(2, size - 3, size - 2, size - 2))
        image.put(border, to=(2, 2, 3, size - 2))
        image.put(border, to=(size - 3, 2, size - 2, size - 2))
        if checked:
            points = [(5, 9), (6, 10), (7, 11), (8, 12), (9, 11), (10, 10), (11, 9), (12, 8), (13, 7), (14, 6)]
            for x, y in points:
                image.put(mark, to=(x, y, x + 1, y + 1))
                image.put(mark, to=(x, y + 1, x + 1, y + 2))
                image.put(mark, to=(x + 1, y, x + 2, y + 1))
        return image

    def _remove_button_focus_layout(self) -> None:
        layout = [
            (
                "Button.border",
                {
                    "sticky": "nswe",
                    "border": "1",
                    "children": [
                        (
                            "Button.padding",
                            {
                                "sticky": "nswe",
                                "children": [("Button.label", {"sticky": "nswe"})],
                            },
                        )
                    ],
                },
            )
        ]
        for style_name in ("TButton", "Accent.TButton", "Success.TButton"):
            try:
                self.style.layout(style_name, layout)
            except tk.TclError:
                pass

    def _remove_notebook_focus_layout(self) -> None:
        layout = [
            (
                "Notebook.tab",
                {
                    "sticky": "nswe",
                    "children": [
                        (
                            "Notebook.padding",
                            {
                                "side": "top",
                                "sticky": "nswe",
                                "children": [("Notebook.label", {"side": "top", "sticky": ""})],
                            },
                        )
                    ],
                },
            )
        ]
        try:
            self.style.layout("TNotebook.Tab", layout)
        except tk.TclError:
            pass

    def _build_widgets(self) -> None:
        main = ttk.Frame(self, style="App.TFrame", padding=(12, 10, 12, 0))
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        header = ttk.Frame(main, style="Header.TFrame", padding=(18, 14, 18, 12))
        header.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))
        ttk.Label(header, text="DClsEcho 数据集查看与训练工作台", style="HeaderTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(
            header,
            text="点迹波形检查、目标类型映射、meta 特征选择和三分支模型训练",
            style="HeaderSub.TLabel",
        ).pack(anchor=tk.W, pady=(4, 0))

        notebook = ttk.Notebook(main)
        notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        viewer_tab = ttk.Frame(notebook, style="App.TFrame", padding=(0, 10, 0, 0))
        train_tab = ttk.Frame(notebook, style="App.TFrame", padding=(0, 10, 0, 0))
        inference_tab = ttk.Frame(notebook, style="App.TFrame", padding=(0, 10, 0, 0))
        self.notebook = notebook
        self.viewer_tab = viewer_tab
        notebook.add(viewer_tab, text="数据查看")
        notebook.add(train_tab, text="模型训练")

        notebook.add(inference_tab, text="回波识别")
        self._build_viewer_tab(viewer_tab)
        self._build_train_tab(train_tab)
        self._build_inference_tab(inference_tab)

        status = ttk.Label(self, textvariable=self.status_var, anchor=tk.W, padding=(12, 7), style="Status.TLabel")
        status.pack(side=tk.BOTTOM, fill=tk.X)
        self._disable_focus_rectangles(self)

    def _disable_focus_rectangles(self, widget: tk.Widget) -> None:
        try:
            widget.configure(takefocus=False)
        except tk.TclError:
            pass
        for child in widget.winfo_children():
            self._disable_focus_rectangles(child)

    def _build_viewer_tab(self, parent: ttk.Frame) -> None:
        top = ttk.Frame(parent, style="Panel.TFrame", padding=(12, 10))
        top.pack(side=tk.TOP, fill=tk.X, padx=10)

        ttk.Label(top, text="数据路径").pack(side=tk.LEFT)
        path_entry = ttk.Entry(top, textvariable=self.path_var)
        path_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 6))
        ttk.Button(top, text="选择目录", command=self.choose_directory).pack(side=tk.LEFT, padx=3)
        ttk.Button(top, text="选择文件", command=self.choose_file).pack(side=tk.LEFT, padx=3)
        ttk.Checkbutton(
            top,
            text="无标签解析",
            variable=self.no_label_var,
            style="Checkmark.TCheckbutton",
            takefocus=False,
        ).pack(side=tk.LEFT, padx=8)
        self.load_button = ttk.Button(top, text="加载数据集", command=self.load_dataset, style="Accent.TButton")
        self.load_button.pack(side=tk.LEFT, padx=3)

        paned = ttk.Panedwindow(parent, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(10, 8))

        left = ttk.Frame(paned, width=400, style="App.TFrame")
        right = ttk.Frame(paned, style="App.TFrame")
        paned.add(left, weight=1)
        paned.add(right, weight=6)

        summary_frame = ttk.LabelFrame(left, text="数据集概要", padding=8)
        summary_frame.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(summary_frame, textvariable=self.summary_var, justify=tk.LEFT).pack(anchor=tk.W)

        range_frame = ttk.LabelFrame(left, text="距离分布统计", padding=8)
        range_frame.pack(side=tk.TOP, fill=tk.BOTH, pady=(8, 0))
        range_controls = ttk.Frame(range_frame, style="Panel.TFrame")
        range_controls.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(range_controls, text="距离段(m)").pack(side=tk.LEFT)
        ttk.Entry(range_controls, textvariable=self.range_bin_width_var, width=8).pack(side=tk.LEFT, padx=(6, 6))
        ttk.Button(range_controls, text="统计", command=self.refresh_range_distribution).pack(side=tk.LEFT)
        ttk.Label(range_frame, textvariable=self.range_stats_var, style="Muted.TLabel", justify=tk.LEFT).pack(
            side=tk.TOP,
            fill=tk.X,
            pady=(6, 4),
        )
        range_table = ttk.Frame(range_frame, style="Panel.TFrame")
        range_table.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.range_tree = ttk.Treeview(range_table, show="headings", height=7)
        range_scroll_y = ttk.Scrollbar(range_table, orient=tk.VERTICAL, command=self.range_tree.yview)
        range_scroll_x = ttk.Scrollbar(range_table, orient=tk.HORIZONTAL, command=self.range_tree.xview)
        self.range_tree.configure(yscrollcommand=range_scroll_y.set, xscrollcommand=range_scroll_x.set)
        self.range_tree.grid(row=0, column=0, sticky="nsew")
        range_scroll_y.grid(row=0, column=1, sticky="ns")
        range_scroll_x.grid(row=1, column=0, sticky="ew")
        range_table.rowconfigure(0, weight=1)
        range_table.columnconfigure(0, weight=1)
        self._clear_range_distribution()

        nav = ttk.LabelFrame(left, text="点迹选择", padding=8)
        nav.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        ttk.Button(nav, text="上一条", command=lambda: self.move_index(-1)).pack(side=tk.LEFT)
        ttk.Entry(nav, textvariable=self.index_var, width=8).pack(side=tk.LEFT, padx=6)
        ttk.Button(nav, text="跳转", command=self.jump_to_index).pack(side=tk.LEFT)
        ttk.Button(nav, text="下一条", command=lambda: self.move_index(1)).pack(side=tk.LEFT, padx=(6, 0))

        list_frame = ttk.LabelFrame(left, text="点迹列表", padding=6)
        list_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(8, 0))
        columns = ("idx", "label", "range", "prt", "mtd", "pc")
        self.tree = ttk.Treeview(list_frame, columns=columns, show="headings", height=18)
        headings = {
            "idx": "序号",
            "label": "目标类型",
            "range": "距离(m)",
            "prt": "脉冲数",
            "mtd": "mtd_dim",
            "pc": "pc_dim",
        }
        widths = {"idx": 58, "label": 155, "range": 82, "prt": 62, "mtd": 94, "pc": 94}
        for col in columns:
            self.tree.heading(col, text=headings[col])
            self.tree.column(col, width=widths[col], anchor=tk.CENTER, stretch=False)
        tree_scroll_y = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.tree.yview)
        tree_scroll_x = ttk.Scrollbar(list_frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=tree_scroll_y.set, xscrollcommand=tree_scroll_x.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll_y.grid(row=0, column=1, sticky="ns")
        tree_scroll_x.grid(row=1, column=0, sticky="ew")
        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)
        self.tree.tag_configure("even", background=TEXT_BG)
        self.tree.tag_configure("odd", background="#f2f7fb")
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)

        info_frame = ttk.LabelFrame(right, text="当前点迹信息", padding=8)
        info_frame.pack(side=tk.TOP, fill=tk.X)
        self.info_text = tk.Text(info_frame, height=7, wrap=tk.WORD)
        self._style_text_widget(self.info_text)
        self.info_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        info_scroll = ttk.Scrollbar(info_frame, orient=tk.VERTICAL, command=self.info_text.yview)
        info_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.info_text.configure(yscrollcommand=info_scroll.set)

        plot_frame = ttk.Frame(right, style="Panel.TFrame", padding=8)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(8, 0))
        self.figure = Figure(figsize=(13.6, 8.4), dpi=100)
        self.figure.patch.set_facecolor(PANEL_BG)
        self.ax_mtd = self.figure.add_subplot(3, 1, 1)
        self.ax_pc = self.figure.add_subplot(3, 1, 2)
        self.ax_fft = self.figure.add_subplot(3, 1, 3)
        self.figure.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)

        self._clear_plot()

    def _build_train_tab(self, parent: ttk.Frame) -> None:
        paned = ttk.Panedwindow(parent, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=8)

        left = ttk.Frame(paned, width=470, style="App.TFrame")
        right = ttk.Frame(paned, style="App.TFrame")
        paned.add(left, weight=1)
        paned.add(right, weight=3)

        data_frame = ttk.LabelFrame(left, text="训练数据", padding=8)
        data_frame.pack(side=tk.TOP, fill=tk.X)
        self._path_row(data_frame, "训练集", self.train_data_var, 0)
        self._path_row(data_frame, "验证集", self.val_data_var, 1)
        self._path_row(data_frame, "测试集", self.test_data_var, 2)
        self._path_row(data_frame, "输出目录", self.out_dir_var, 3, file_button=False)
        ttk.Button(data_frame, text="从查看路径自动填入 train/test", command=self.autofill_train_test_paths).grid(
            row=4,
            column=1,
            columnspan=3,
            sticky="ew",
            pady=(6, 0),
        )
        data_frame.columnconfigure(1, weight=1)

        param_frame = ttk.LabelFrame(left, text="训练参数", padding=8)
        param_frame.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        self._entry_row(param_frame, "epochs", self.epochs_var, 0)
        self._entry_row(param_frame, "batch_size", self.batch_size_var, 1)
        self._entry_row(param_frame, "lr", self.lr_var, 2)
        self._entry_row(param_frame, "weight_decay", self.weight_decay_var, 3)
        self._entry_row(param_frame, "dropout", self.dropout_var, 4)
        self._entry_row(param_frame, "评估距离段(m)", self.train_distance_bin_width_var, 5)
        ttk.Label(param_frame, text="device").grid(row=6, column=0, sticky="w", pady=3)
        ttk.Combobox(
            param_frame,
            textvariable=self.device_var,
            values=("auto", "cpu", "cuda"),
            state="readonly",
            width=12,
        ).grid(row=6, column=1, sticky="ew", pady=3)
        ttk.Checkbutton(
            param_frame,
            text="使用类别权重",
            variable=self.class_weight_var,
            style="Checkmark.TCheckbutton",
            takefocus=False,
        ).grid(
            row=7,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(4, 0),
        )
        param_frame.columnconfigure(1, weight=1)

        action_frame = ttk.Frame(left, style="App.TFrame")
        action_frame.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        self.train_button = ttk.Button(action_frame, text="开始训练", command=self.start_training, style="Success.TButton")
        self.train_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(action_frame, text="清空日志", command=self._clear_train_log).pack(side=tk.LEFT, padx=(8, 0))

        meta_frame = ttk.LabelFrame(left, text="meta 特征选择", padding=8)
        meta_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(8, 0))
        meta_frame.rowconfigure(0, weight=1)
        meta_frame.columnconfigure(0, weight=1)
        meta_canvas = tk.Canvas(meta_frame, background=PANEL_BG, highlightthickness=0, borderwidth=0)
        meta_scroll = ttk.Scrollbar(meta_frame, orient=tk.VERTICAL, command=meta_canvas.yview)
        meta_canvas.configure(yscrollcommand=meta_scroll.set)
        meta_canvas.grid(row=0, column=0, sticky="nsew")
        meta_scroll.grid(row=0, column=1, sticky="ns")
        meta_inner = ttk.Frame(meta_canvas, style="Panel.TFrame")
        meta_window = meta_canvas.create_window((0, 0), window=meta_inner, anchor=tk.NW)

        def update_meta_scrollregion(_event: tk.Event) -> None:
            meta_canvas.configure(scrollregion=meta_canvas.bbox("all"))

        def fit_meta_inner_width(event: tk.Event) -> None:
            meta_canvas.itemconfigure(meta_window, width=event.width)

        def wheel_meta(event: tk.Event) -> None:
            meta_canvas.yview_scroll(-int(event.delta / 120), "units")

        meta_inner.bind("<Configure>", update_meta_scrollregion)
        meta_canvas.bind("<Configure>", fit_meta_inner_width)
        meta_canvas.bind("<MouseWheel>", wheel_meta)
        meta_inner.bind("<MouseWheel>", wheel_meta)
        for row, name in enumerate(META_FEATURE_NAMES):
            ttk.Checkbutton(
                meta_inner,
                text=f"{row + 1}. {META_DESCRIPTIONS.get(name, name)}",
                variable=self.meta_vars[name],
                command=self._update_model_preview,
                style="Checkmark.TCheckbutton",
                takefocus=False,
            ).grid(row=row, column=0, sticky="w", pady=1)
        button_row = len(META_FEATURE_NAMES)
        ttk.Button(meta_inner, text="默认特征", command=self.select_core_meta).grid(
            row=button_row,
            column=0,
            sticky="ew",
            pady=(8, 2),
        )
        ttk.Button(meta_inner, text="全部8维", command=self.select_all_meta).grid(
            row=button_row + 1,
            column=0,
            sticky="ew",
            pady=2,
        )
        meta_inner.columnconfigure(0, weight=1)

        model_frame = ttk.LabelFrame(right, text="模型结构预览", padding=8)
        model_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        model_frame.rowconfigure(0, weight=1)
        model_frame.columnconfigure(0, weight=2)
        model_frame.columnconfigure(1, weight=1)

        self.model_figure = Figure(figsize=(8.4, 4.4), dpi=100)
        self.model_figure.patch.set_facecolor(PANEL_BG)
        self.model_ax = self.model_figure.add_subplot(1, 1, 1)
        self.model_canvas = FigureCanvasTkAgg(self.model_figure, master=model_frame)
        self.model_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        self.model_text = tk.Text(model_frame, width=38, height=12, wrap=tk.WORD)
        self._style_text_widget(self.model_text)
        self.model_text.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.model_text.configure(state=tk.DISABLED)

        log_frame = ttk.LabelFrame(right, text="训练日志", padding=8)
        log_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(8, 0))
        self.train_log = tk.Text(log_frame, height=14, wrap=tk.WORD)
        self._style_text_widget(self.train_log, mono=True)
        self.train_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.train_log.yview)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.train_log.configure(yscrollcommand=log_scroll.set)

    def _build_inference_tab(self, parent: ttk.Frame) -> None:
        paned = ttk.Panedwindow(parent, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=8)

        left = ttk.Frame(paned, width=520, style="App.TFrame")
        right = ttk.Frame(paned, style="App.TFrame")
        paned.add(left, weight=1)
        paned.add(right, weight=4)

        input_frame = ttk.LabelFrame(left, text="识别输入", padding=8)
        input_frame.pack(side=tk.TOP, fill=tk.X)
        input_frame.columnconfigure(1, weight=1)

        ttk.Label(input_frame, text="权重文件").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(input_frame, textvariable=self.infer_checkpoint_var).grid(
            row=0, column=1, sticky="ew", padx=(6, 4), pady=3
        )
        ttk.Button(input_frame, text="文件", command=self.choose_inference_checkpoint).grid(
            row=0, column=2, sticky="ew", padx=2, pady=3
        )
        self.infer_load_checkpoint_button = ttk.Button(
            input_frame,
            text="加载权重",
            command=self.load_inference_checkpoint,
            style="Accent.TButton",
        )
        self.infer_load_checkpoint_button.grid(row=0, column=3, sticky="ew", padx=2, pady=3)

        ttk.Label(input_frame, text="录制回波").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(input_frame, textvariable=self.infer_data_var).grid(
            row=1, column=1, sticky="ew", padx=(6, 4), pady=3
        )
        ttk.Button(input_frame, text="文件", command=lambda: self.choose_inference_data(False)).grid(
            row=1, column=2, sticky="ew", padx=2, pady=3
        )
        ttk.Button(input_frame, text="目录", command=lambda: self.choose_inference_data(True)).grid(
            row=1, column=3, sticky="ew", padx=2, pady=3
        )

        ttk.Label(input_frame, text="device").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Combobox(
            input_frame,
            textvariable=self.infer_device_var,
            values=("auto", "cpu", "cuda"),
            state="readonly",
            width=10,
        ).grid(row=2, column=1, sticky="w", padx=(6, 4), pady=3)
        ttk.Label(input_frame, text="batch").grid(row=2, column=2, sticky="e", padx=(8, 2), pady=3)
        ttk.Entry(input_frame, textvariable=self.infer_batch_size_var, width=8).grid(
            row=2, column=3, sticky="ew", padx=2, pady=3
        )

        status_frame = ttk.LabelFrame(left, text="加载状态", padding=8)
        status_frame.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        ttk.Label(status_frame, textvariable=self.infer_weight_status_var, justify=tk.LEFT).pack(anchor=tk.W)
        ttk.Label(status_frame, textvariable=self.infer_data_status_var, justify=tk.LEFT).pack(anchor=tk.W, pady=(4, 0))
        ttk.Label(status_frame, textvariable=self.infer_status_var, style="Muted.TLabel", justify=tk.LEFT).pack(
            anchor=tk.W,
            pady=(4, 0),
        )

        action_frame = ttk.Frame(left, style="App.TFrame")
        action_frame.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        self.infer_load_data_button = ttk.Button(
            action_frame,
            text="加载录制回波",
            command=self.load_inference_data,
            style="Accent.TButton",
        )
        self.infer_load_data_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.infer_start_button = ttk.Button(
            action_frame,
            text="开始识别",
            command=self.start_inference,
            style="Success.TButton",
        )
        self.infer_start_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))

        summary_frame = ttk.LabelFrame(left, text="识别概览", padding=8)
        summary_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(8, 0))
        ttk.Label(summary_frame, textvariable=self.infer_summary_var, justify=tk.LEFT, wraplength=470).pack(
            side=tk.TOP,
            fill=tk.X,
        )
        export_frame = ttk.Frame(summary_frame, style="Panel.TFrame")
        export_frame.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        self.infer_export_json_button = ttk.Button(export_frame, text="导出 JSON", command=self.export_inference_json)
        self.infer_export_json_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.infer_export_csv_button = ttk.Button(export_frame, text="导出 CSV", command=self.export_inference_csv)
        self.infer_export_csv_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))

        result_book = ttk.Notebook(right)
        result_book.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        track_tab = ttk.Frame(result_book, style="Panel.TFrame", padding=8)
        echo_tab = ttk.Frame(result_book, style="Panel.TFrame", padding=8)
        result_book.add(track_tab, text="航迹汇总")
        result_book.add(echo_tab, text="回波明细")

        track_columns = ("idx", "rowid", "track_save", "track_raw", "echoes", "pred", "score", "range")
        self.infer_track_tree = ttk.Treeview(track_tab, columns=track_columns, show="headings", height=18)
        track_headings = {
            "idx": "序号",
            "rowid": "rowid",
            "track_save": "保存航迹",
            "track_raw": "原始航迹",
            "echoes": "回波数",
            "pred": "识别结果",
            "score": "置信度",
            "range": "距离(m)",
        }
        track_widths = {
            "idx": 58,
            "rowid": 70,
            "track_save": 90,
            "track_raw": 90,
            "echoes": 70,
            "pred": 180,
            "score": 82,
            "range": 170,
        }
        for col in track_columns:
            self.infer_track_tree.heading(col, text=track_headings[col])
            self.infer_track_tree.column(col, width=track_widths[col], anchor=tk.CENTER, stretch=False)
        track_scroll_y = ttk.Scrollbar(track_tab, orient=tk.VERTICAL, command=self.infer_track_tree.yview)
        track_scroll_x = ttk.Scrollbar(track_tab, orient=tk.HORIZONTAL, command=self.infer_track_tree.xview)
        self.infer_track_tree.configure(yscrollcommand=track_scroll_y.set, xscrollcommand=track_scroll_x.set)
        self.infer_track_tree.grid(row=0, column=0, sticky="nsew")
        track_scroll_y.grid(row=0, column=1, sticky="ns")
        track_scroll_x.grid(row=1, column=0, sticky="ew")
        track_tab.rowconfigure(0, weight=1)
        track_tab.columnconfigure(0, weight=1)
        self.infer_track_tree.tag_configure("even", background=TEXT_BG)
        self.infer_track_tree.tag_configure("odd", background="#f2f7fb")
        self.infer_track_tree.bind("<<TreeviewSelect>>", self.on_inference_track_select)

        echo_columns = ("idx", "rowid", "track", "point", "echo", "range", "pred", "score", "probs")
        self.infer_echo_tree = ttk.Treeview(echo_tab, columns=echo_columns, show="headings", height=18)
        echo_headings = {
            "idx": "序号",
            "rowid": "rowid",
            "track": "航迹",
            "point": "点迹",
            "echo": "回波",
            "range": "距离(m)",
            "pred": "识别结果",
            "score": "置信度",
            "probs": "概率",
        }
        echo_widths = {
            "idx": 58,
            "rowid": 70,
            "track": 80,
            "point": 70,
            "echo": 60,
            "range": 82,
            "pred": 180,
            "score": 82,
            "probs": 420,
        }
        for col in echo_columns:
            self.infer_echo_tree.heading(col, text=echo_headings[col])
            self.infer_echo_tree.column(col, width=echo_widths[col], anchor=tk.CENTER, stretch=False)
        echo_scroll_y = ttk.Scrollbar(echo_tab, orient=tk.VERTICAL, command=self.infer_echo_tree.yview)
        echo_scroll_x = ttk.Scrollbar(echo_tab, orient=tk.HORIZONTAL, command=self.infer_echo_tree.xview)
        self.infer_echo_tree.configure(yscrollcommand=echo_scroll_y.set, xscrollcommand=echo_scroll_x.set)
        self.infer_echo_tree.grid(row=0, column=0, sticky="nsew")
        echo_scroll_y.grid(row=0, column=1, sticky="ns")
        echo_scroll_x.grid(row=1, column=0, sticky="ew")
        echo_tab.rowconfigure(0, weight=1)
        echo_tab.columnconfigure(0, weight=1)
        self.infer_echo_tree.tag_configure("even", background=TEXT_BG)
        self.infer_echo_tree.tag_configure("odd", background="#f2f7fb")
        self.infer_echo_tree.bind("<<TreeviewSelect>>", self.on_inference_echo_select)
        self.infer_echo_tree.bind("<Double-1>", self.open_selected_inference_echo)

        detail_frame = ttk.LabelFrame(right, text="结果详情", padding=8)
        detail_frame.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        self.infer_detail_text = tk.Text(detail_frame, height=8, wrap=tk.WORD)
        self._style_text_widget(self.infer_detail_text)
        self.infer_detail_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        detail_scroll = ttk.Scrollbar(detail_frame, orient=tk.VERTICAL, command=self.infer_detail_text.yview)
        detail_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.infer_detail_text.configure(yscrollcommand=detail_scroll.set)

        detail_actions = ttk.Frame(right, style="App.TFrame")
        detail_actions.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))
        ttk.Button(detail_actions, text="查看选中回波波形", command=self.open_selected_inference_echo).pack(
            side=tk.LEFT,
            fill=tk.X,
            expand=True,
        )
        self._clear_inference_results()

    def _path_row(
        self,
        parent: ttk.LabelFrame,
        label: str,
        var: tk.StringVar,
        row: int,
        file_button: bool = True,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=(6, 4), pady=3)
        ttk.Button(parent, text="目录", command=lambda v=var: self.choose_path_for_var(v, True)).grid(
            row=row,
            column=2,
            sticky="ew",
            padx=2,
            pady=3,
        )
        if file_button:
            ttk.Button(parent, text="文件", command=lambda v=var: self.choose_path_for_var(v, False)).grid(
                row=row,
                column=3,
                sticky="ew",
                padx=2,
                pady=3,
            )

    @staticmethod
    def _entry_row(parent: ttk.LabelFrame, label: str, var: tk.Variable, row: int) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=3)

    @staticmethod
    def _style_text_widget(widget: tk.Text, mono: bool = False) -> None:
        font = ("Consolas", 9) if mono else ("Microsoft YaHei UI", 9)
        widget.configure(
            background=TEXT_BG,
            foreground=TEXT_FG,
            insertbackground=ACCENT_DARK,
            selectbackground=ACCENT,
            selectforeground="#ffffff",
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=ACCENT,
            padx=8,
            pady=6,
            font=font,
        )

    @staticmethod
    def _style_axis(ax) -> None:
        ax.set_facecolor(TEXT_BG)
        ax.tick_params(colors=MUTED_FG, labelsize=8)
        ax.xaxis.label.set_color(MUTED_FG)
        ax.yaxis.label.set_color(MUTED_FG)
        ax.title.set_color(TEXT_FG)
        for spine in ax.spines.values():
            spine.set_color(BORDER)

    def choose_directory(self) -> None:
        path = filedialog.askdirectory(title="选择数据集目录")
        if path:
            self.path_var.set(path)

    def choose_file(self) -> None:
        path = filedialog.askopenfilename(
            title="选择数据文件",
            filetypes=[
                ("Dataset files", "*.db *.sqlite *.sqlite3 *.npz"),
                ("SQLite DB", "*.db *.sqlite *.sqlite3"),
                ("NPZ", "*.npz"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.path_var.set(path)

    def choose_path_for_var(self, var: tk.StringVar, directory: bool) -> None:
        if directory:
            path = filedialog.askdirectory(title="选择目录")
        else:
            path = filedialog.askopenfilename(
                title="选择数据文件",
                filetypes=[
                    ("Dataset files", "*.db *.sqlite *.sqlite3 *.npz"),
                    ("SQLite DB", "*.db *.sqlite *.sqlite3"),
                    ("NPZ", "*.npz"),
                    ("All files", "*.*"),
                ],
            )
        if path:
            var.set(path)

    def autofill_train_test_paths(self) -> None:
        raw = self.path_var.get().strip()
        if not raw:
            raw = filedialog.askdirectory(title="选择包含 train/test 的数据集根目录")
        if not raw:
            return
        root = Path(raw).expanduser()
        train_dir = root / "train"
        test_dir = root / "test"
        if train_dir.exists():
            self.train_data_var.set(str(train_dir))
        else:
            self.train_data_var.set(str(root))
        if test_dir.exists():
            self.test_data_var.set(str(test_dir))
        self.status_var.set("已根据查看路径填入训练集/测试集路径")

    def load_dataset(self) -> None:
        path = self.path_var.get().strip()
        if not path:
            messagebox.showwarning("缺少路径", "请先选择数据路径。")
            return
        if self.load_thread is not None and self.load_thread.is_alive():
            return

        self.load_button.configure(state=tk.DISABLED)
        self.status_var.set("正在解析数据集，请稍候...")
        self.summary_var.set("加载中...")
        self.records = []
        self.current_index = -1
        self._clear_tree()
        self._clear_range_distribution("加载中...")
        self._clear_plot()
        self._set_info("")

        require_label = not self.no_label_var.get()

        def worker() -> None:
            try:
                records = load_records(path, require_label=require_label)
            except Exception as exc:  # noqa: BLE001 - UI diagnostic
                self.after(0, lambda error=exc: self._finish_load_error(error))
                return
            self.after(0, lambda: self._finish_load_success(path, records))

        self.load_thread = threading.Thread(target=worker, daemon=True)
        self.load_thread.start()

    def _finish_load_error(self, exc: Exception) -> None:
        self.load_button.configure(state=tk.NORMAL)
        self.status_var.set("加载失败")
        self.summary_var.set("加载失败")
        self._clear_range_distribution("加载失败")
        messagebox.showerror("加载失败", str(exc))

    def _finish_load_success(self, path: str, records: list[RadarSample]) -> None:
        self.load_button.configure(state=tk.NORMAL)
        self.records = records
        self.current_index = 0 if records else -1
        self._populate_summary(path)
        self.refresh_range_distribution(show_errors=False)
        self._populate_tree()
        if records:
            self.show_record(0)
        self.status_var.set(f"加载完成: {len(records)} 条点迹")

    def _populate_summary(self, path: str) -> None:
        label_counts = Counter(_display_label(r.label) for r in self.records)
        mtd_dims = Counter(_format_dim(r.mtd_row, r.mtd_col, r.mtd_ch) for r in self.records)
        pc_dims = Counter(_format_dim(r.pc_row, r.pc_col, r.pc_ch) for r in self.records)
        lines = [
            f"路径: {path}",
            f"点迹数: {len(self.records)}",
            f"列表预览: 前 {min(len(self.records), TREE_PREVIEW_LIMIT)} 条，可输入序号跳转任意点迹",
            f"目标类型统计: {dict(label_counts.most_common())}",
            f"mtd_dim: {dict(mtd_dims.most_common(5))}",
            f"pc_dim: {dict(pc_dims.most_common(5))}",
        ]
        self.summary_var.set("\n".join(lines))

    def _parse_range_bin_width(self) -> float:
        try:
            bin_width = float(self.range_bin_width_var.get())
        except ValueError as exc:
            raise ValueError("距离段宽度必须是数字。") from exc
        if not np.isfinite(bin_width) or bin_width <= 0:
            raise ValueError("距离段宽度必须大于 0。")
        return float(bin_width)

    def _clear_range_distribution(self, message: str = "未加载") -> None:
        if not hasattr(self, "range_tree"):
            return
        self.range_stats_var.set(message)
        self.range_tree.configure(columns=("range_bin", "total"))
        self.range_tree.heading("range_bin", text="距离段(m)")
        self.range_tree.heading("total", text="总数")
        self.range_tree.column("range_bin", width=110, minwidth=92, anchor=tk.CENTER, stretch=False)
        self.range_tree.column("total", width=58, minwidth=52, anchor=tk.CENTER, stretch=False)
        for iid in self.range_tree.get_children():
            self.range_tree.delete(iid)

    def refresh_range_distribution(self, show_errors: bool = True) -> None:
        if not self.records:
            self._clear_range_distribution("未加载数据")
            return
        try:
            bin_width = self._parse_range_bin_width()
        except ValueError as exc:
            self.range_stats_var.set(str(exc))
            if show_errors:
                messagebox.showwarning("距离段设置错误", str(exc))
            return

        labels, rows, valid_count, span = _range_distribution(self.records, bin_width)
        if span is None:
            self._clear_range_distribution("没有可统计的有效距离")
            return

        label_columns = [f"label_{idx}" for idx in range(len(labels))]
        columns = ("range_bin", "total", *label_columns)
        self.range_tree.configure(columns=columns)
        self.range_tree.heading("range_bin", text="距离段(m)")
        self.range_tree.heading("total", text="总数")
        self.range_tree.column("range_bin", width=110, minwidth=92, anchor=tk.CENTER, stretch=False)
        self.range_tree.column("total", width=58, minwidth=52, anchor=tk.CENTER, stretch=False)
        for col, label in zip(label_columns, labels):
            self.range_tree.heading(col, text=label)
            self.range_tree.column(col, width=128, minwidth=96, anchor=tk.CENTER, stretch=False)

        for iid in self.range_tree.get_children():
            self.range_tree.delete(iid)
        for row_idx, (_start, bin_label, total, counts) in enumerate(rows):
            values = [bin_label, total, *(counts.get(label, 0) for label in labels)]
            self.range_tree.insert("", tk.END, iid=f"range_{row_idx}", values=values)

        skipped = len(self.records) - valid_count
        suffix = f"；跳过无效距离 {skipped} 条" if skipped else ""
        min_range, max_range = span
        self.range_stats_var.set(
            f"范围 {_format_distance_edge(min_range)}-{_format_distance_edge(max_range)} m；"
            f"段宽 {_format_distance_edge(bin_width)} m；有效 {valid_count} 条{suffix}"
        )

    def _populate_tree(self) -> None:
        self._clear_tree()
        for idx, rec in enumerate(self.records[:TREE_PREVIEW_LIMIT]):
            self.tree.insert(
                "",
                tk.END,
                iid=str(idx),
                values=(
                    idx + 1,
                    _display_label(rec.label),
                    f"{rec.range_m:.1f}",
                    f"{rec.prt_nbr:.0f}",
                    _format_dim(rec.mtd_row, rec.mtd_col, rec.mtd_ch),
                    _format_dim(rec.pc_row, rec.pc_col, rec.pc_ch),
                ),
                tags=("odd" if idx % 2 else "even",),
            )

    def _clear_tree(self) -> None:
        for iid in self.tree.get_children():
            self.tree.delete(iid)

    def _clear_plot(self) -> None:
        self.ax_mtd.clear()
        self.ax_pc.clear()
        self.ax_fft.clear()
        self.ax_mtd.set_title("mtd_dim [1,129,2] 数据")
        self.ax_pc.set_title("pc_dim 数据")
        self.ax_fft.set_title("pc_echo FFT 频谱")
        for ax in (self.ax_mtd, self.ax_pc, self.ax_fft):
            self._style_axis(ax)
            ax.set_xlabel("sample index")
            ax.set_ylabel("amplitude")
            ax.grid(True, alpha=0.25, color="#9fb7c8")
        self.ax_fft.set_xlabel("frequency (Hz)")
        self.ax_fft.set_ylabel("magnitude (dB)")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _set_info(self, text: str) -> None:
        self.info_text.configure(state=tk.NORMAL)
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert("1.0", text)
        self.info_text.configure(state=tk.DISABLED)

    def on_tree_select(self, _event: tk.Event) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        try:
            index = int(selection[0])
        except ValueError:
            return
        if index != self.current_index:
            self.show_record(index, select_tree=False)

    def jump_to_index(self) -> None:
        if not self.records:
            return
        try:
            index = int(self.index_var.get()) - 1
        except ValueError:
            messagebox.showwarning("序号错误", "请输入有效的点迹序号。")
            return
        self.show_record(index)

    def move_index(self, delta: int) -> None:
        if not self.records:
            return
        base = self.current_index if self.current_index >= 0 else 0
        self.show_record(base + int(delta))

    def show_record(self, index: int, select_tree: bool = True) -> None:
        if not self.records:
            return
        index = max(0, min(int(index), len(self.records) - 1))
        self.current_index = index
        self.index_var.set(str(index + 1))
        rec = self.records[index]
        self._set_info(_record_info(rec, index, len(self.records)))
        self._draw_record(rec)
        self.status_var.set(f"当前点迹: {index + 1} / {len(self.records)}")

        if select_tree:
            iid = str(index)
            if self.tree.exists(iid):
                self.tree.selection_set(iid)
                self.tree.focus(iid)
                self.tree.see(iid)

    def _draw_record(self, rec: RadarSample) -> None:
        mtd_data, mtd_status = _reshape_echo(rec.mtd_echo, rec.mtd_row, rec.mtd_col, rec.mtd_ch)
        pc_data, pc_status = _reshape_echo(rec.pc_echo, rec.pc_row, rec.pc_col, rec.pc_ch)

        self.ax_mtd.clear()
        self.ax_pc.clear()
        self.ax_fft.clear()
        self._draw_series(
            self.ax_mtd,
            f"mtd_echo 脉压/距离维数据: mtd_dim={_format_dim(rec.mtd_row, rec.mtd_col, rec.mtd_ch)}",
            mtd_data,
            int(rec.mtd_col),
            mtd_status,
        )
        self._draw_series(
            self.ax_pc,
            f"pc_echo 多普勒/脉冲维数据: pc_dim={_format_dim(rec.pc_row, rec.pc_col, rec.pc_ch)}",
            pc_data,
            int(rec.pc_col),
            pc_status,
        )
        self._draw_fft_series(
            self.ax_fft,
            f"pc_echo FFT 频谱: pc_dim={_format_dim(rec.pc_row, rec.pc_col, rec.pc_ch)}",
            pc_data,
            pc_status,
            rec.prt_us,
        )
        self.figure.tight_layout()
        self.canvas.draw_idle()

    @staticmethod
    def _draw_series(ax, title: str, data: np.ndarray, expected_points: int, status: str) -> None:
        ax.set_title(title)
        EchoDatasetViewer._style_axis(ax)
        ax.set_xlabel("sample index")
        ax.set_ylabel("amplitude")
        ax.grid(True, alpha=0.25, color="#9fb7c8")
        if data.size == 0:
            if expected_points > 0:
                ax.set_xlim(0, max(1, expected_points - 1))
            ax.text(
                0.5,
                0.5,
                f"no payload data\nexpected points: {expected_points}\nstatus: {status}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            return

        x = np.arange(data.shape[0])
        ax.plot(x, _series_abs(data), label="ABS", linewidth=1.7, color=ACCENT)
        ax.plot(x, data[:, 0], label="CH1", linewidth=0.9, alpha=0.78, color="#d4872d")
        if data.shape[1] >= 2:
            ax.plot(x, data[:, 1], label="CH2", linewidth=0.9, alpha=0.78, color="#5f7dc8")
        ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor=PANEL_BG, edgecolor=BORDER)
        ax.text(
            0.01,
            0.98,
            f"points={data.shape[0]}, channels={data.shape[1]}, status={status}",
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )

    @staticmethod
    def _draw_fft_series(ax, title: str, data: np.ndarray, status: str, prt_us: float) -> None:
        ax.set_title(title)
        EchoDatasetViewer._style_axis(ax)
        ax.set_ylabel("magnitude (dB)")
        ax.grid(True, alpha=0.25, color="#9fb7c8")
        bins, magnitude, mode, x_label = _fft_spectrum(data, prt_us)
        ax.set_xlabel(x_label)
        if bins.size == 0:
            ax.text(
                0.5,
                0.5,
                f"no complex IQ FFT data\nmode: {mode}\nstatus: {status}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            return

        ax.plot(bins, magnitude, label="20log10(|FFT|)", linewidth=1.4, color="#7a5bc7")
        ax.axvline(0.0, color=BORDER, linewidth=0.9, linestyle="--")
        ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor=PANEL_BG, edgecolor=BORDER)
        ax.text(
            0.01,
            0.98,
            f"points={data.shape[0]}, channels={data.shape[1]}, mode={mode}, status={status}",
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )

    def select_core_meta(self) -> None:
        for name, var in self.meta_vars.items():
            var.set(name in DEFAULT_META_FEATURE_NAMES)
        self._update_model_preview()

    def select_all_meta(self) -> None:
        for var in self.meta_vars.values():
            var.set(True)
        self._update_model_preview()

    def _selected_meta_features(self) -> list[str]:
        return [name for name in META_FEATURE_NAMES if self.meta_vars[name].get()]

    def _update_model_preview(self) -> None:
        if not hasattr(self, "model_ax"):
            return
        selected = self._selected_meta_features()
        meta_dim = len(selected)
        class_count = 3
        total_params = 0
        try:
            model = RadarThreeBranchNet(num_classes=class_count, meta_dim=max(meta_dim, 1))
            total_params = sum(int(p.numel()) for p in model.parameters())
        except Exception:
            total_params = 0

        self._draw_model_diagram(meta_dim)
        text = [
            "输入/输出约定",
            "",
            "mtd_echo: [batch, prt_nbr]",
            "mtd_mask: [batch, prt_nbr]",
            "pc_echo: [batch, prt_nbr]",
            "pc_mask: [batch, prt_nbr]",
            "pc_spectrum: [batch, prt_nbr]",
            "pc_spectrum_mask: [batch, prt_nbr]",
            f"meta: [batch, {meta_dim}]",
            f"logits: [batch, {class_count}]",
            "",
            f"已选择 meta 特征: {meta_dim}",
            *(f"- {name}" for name in selected),
        ]
        if total_params:
            text.extend(["", f"预览参数量: {total_params:,}"])
        self.model_text.configure(state=tk.NORMAL)
        self.model_text.delete("1.0", tk.END)
        self.model_text.insert("1.0", "\n".join(text))
        self.model_text.configure(state=tk.DISABLED)

    def _draw_model_diagram(self, meta_dim: int) -> None:
        ax = self.model_ax
        ax.clear()
        ax.set_facecolor(PANEL_BG)
        ax.axis("off")
        boxes = [
            ("mtd_echo\n长度 prt_nbr", 0.05, 0.76, 0.18, 0.14, "#eef4f8", "#8aa8b8"),
            ("MTD 分支\n1D CNN + Pool", 0.31, 0.76, 0.20, 0.14, "#dcecf6", ACCENT),
            ("pc_echo\n慢时间", 0.05, 0.53, 0.18, 0.14, "#eef4f8", "#8aa8b8"),
            ("PC 时域分支\n1D CNN + Pool", 0.31, 0.53, 0.20, 0.14, "#f6ead8", "#c78335"),
            ("pc_spectrum\nFFT+shift+abs", 0.05, 0.30, 0.18, 0.14, "#eef4f8", "#8aa8b8"),
            ("PC 频谱分支\n1D CNN + Pool", 0.31, 0.30, 0.20, 0.14, "#f2e7fb", "#7a5bc7"),
            (f"meta\n{meta_dim} 维", 0.05, 0.07, 0.18, 0.14, "#eef4f8", "#8aa8b8"),
            ("Meta 分支\nMLP", 0.31, 0.07, 0.20, 0.14, "#e2f1e8", SUCCESS),
            ("特征拼接", 0.60, 0.42, 0.16, 0.16, "#e2eef4", ACCENT_DARK),
            ("分类头\nMLP", 0.81, 0.42, 0.14, 0.16, "#e5f3ee", SUCCESS),
        ]
        for label, x, y, w, h, face, edge in boxes:
            ax.add_patch(
                matplotlib.patches.FancyBboxPatch(
                    (x, y),
                    w,
                    h,
                    boxstyle="round,pad=0.02,rounding_size=0.015",
                    linewidth=1.0,
                    edgecolor=edge,
                    facecolor=face,
                )
            )
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)

        arrows = [
            ((0.23, 0.83), (0.31, 0.83)),
            ((0.23, 0.60), (0.31, 0.60)),
            ((0.23, 0.37), (0.31, 0.37)),
            ((0.23, 0.14), (0.31, 0.14)),
            ((0.51, 0.83), (0.60, 0.52)),
            ((0.51, 0.60), (0.60, 0.48)),
            ((0.51, 0.37), (0.60, 0.44)),
            ((0.51, 0.14), (0.60, 0.40)),
            ((0.76, 0.50), (0.81, 0.50)),
        ]
        for start, end in arrows:
            ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": ACCENT_DARK, "lw": 1.2})
        ax.text(0.88, 0.32, "3 类 logits", ha="center", va="center", fontsize=9, color=TEXT_FG)
        self.model_figure.tight_layout()
        self.model_canvas.draw_idle()

    def start_training(self) -> None:
        if self.train_thread is not None and self.train_thread.is_alive():
            return
        train_path = self.train_data_var.get().strip()
        test_path = self.test_data_var.get().strip()
        val_path = self.val_data_var.get().strip()
        out_dir = self.out_dir_var.get().strip()
        if not train_path:
            self.autofill_train_test_paths()
            train_path = self.train_data_var.get().strip()
            test_path = self.test_data_var.get().strip()
        if not train_path:
            messagebox.showwarning("缺少训练集", "请先选择训练集路径。")
            return
        if not out_dir:
            messagebox.showwarning("缺少输出目录", "请先选择权重保存目录。")
            return
        selected_meta = self._selected_meta_features()
        if not selected_meta:
            messagebox.showwarning("缺少 meta 特征", "请至少选择一个 meta 特征。")
            return
        try:
            cfg = TrainConfig(
                train_data=train_path,
                val_data=val_path,
                test_data=test_path,
                out_dir=out_dir,
                epochs=int(self.epochs_var.get()),
                batch_size=int(self.batch_size_var.get()),
                lr=float(self.lr_var.get()),
                weight_decay=float(self.weight_decay_var.get()),
                dropout=float(self.dropout_var.get()),
                class_weight=bool(self.class_weight_var.get()),
                distance_bin_width_m=float(self.train_distance_bin_width_var.get()),
                device=self.device_var.get(),
                meta_features=",".join(selected_meta),
            )
        except Exception as exc:  # noqa: BLE001 - UI validation
            messagebox.showerror("训练参数错误", str(exc))
            return

        self._clear_train_log()
        self._append_train_log("开始训练...\n")
        self._append_train_log(f"训练集: {cfg.train_data}\n")
        if cfg.val_data:
            self._append_train_log(f"验证集: {cfg.val_data}\n")
        if cfg.test_data:
            self._append_train_log(f"测试集: {cfg.test_data}\n")
        self._append_train_log(f"输出目录: {cfg.out_dir}\n")
        self._append_train_log(f"meta_features: {selected_meta}\n")
        self._append_train_log(f"distance_bin_width_m: {cfg.distance_bin_width_m:g}\n\n")
        self.train_button.configure(state=tk.DISABLED)
        self.status_var.set("训练中...")

        def worker() -> None:
            writer = TkLogWriter(self)
            try:
                with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                    summary = train_model(cfg)
            except Exception as exc:  # noqa: BLE001 - UI diagnostic
                self.after(0, lambda error=exc: self._finish_training_error(error))
                return
            self.after(0, lambda: self._finish_training_success(summary, cfg))

        self.train_thread = threading.Thread(target=worker, daemon=True)
        self.train_thread.start()

    def _finish_training_error(self, exc: Exception) -> None:
        self.train_button.configure(state=tk.NORMAL)
        self.status_var.set("训练失败")
        self._append_train_log(f"\n训练失败: {exc}\n")
        messagebox.showerror("训练失败", str(exc))

    def _finish_training_success(self, summary: dict, cfg: TrainConfig) -> None:
        self.train_button.configure(state=tk.NORMAL)
        self.status_var.set("训练完成")
        best_path = Path(cfg.out_dir).expanduser().resolve() / "best.pth"
        last_path = Path(cfg.out_dir).expanduser().resolve() / "last.pth"
        best_acc = summary.get("best_val_accuracy", None)
        self._append_train_log("\n训练完成。\n")
        if best_acc is not None:
            self._append_train_log(f"best_val_accuracy: {float(best_acc):.4f}\n")
        self._append_train_log(f"best.pth: {best_path}\n")
        self._append_train_log(f"last.pth: {last_path}\n")

    def _append_train_log(self, text: str) -> None:
        self.train_log.configure(state=tk.NORMAL)
        self.train_log.insert(tk.END, text)
        self.train_log.see(tk.END)
        self.train_log.configure(state=tk.NORMAL)

    def _clear_train_log(self) -> None:
        self.train_log.configure(state=tk.NORMAL)
        self.train_log.delete("1.0", tk.END)
        self.train_log.configure(state=tk.NORMAL)

    def choose_inference_checkpoint(self) -> None:
        path = filedialog.askopenfilename(
            title="选择识别权重",
            filetypes=[
                ("PyTorch weights", "*.pth *.pt"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.infer_checkpoint_var.set(path)

    def choose_inference_data(self, directory: bool) -> None:
        if directory:
            path = filedialog.askdirectory(title="选择录制回波目录")
        else:
            path = filedialog.askopenfilename(
                title="选择录制回波数据",
                filetypes=[
                    ("Radar data", "*.db *.sqlite *.sqlite3 *.npz"),
                    ("SQLite DB", "*.db *.sqlite *.sqlite3"),
                    ("NPZ", "*.npz"),
                    ("All files", "*.*"),
                ],
            )
        if path:
            self.infer_data_var.set(path)

    def _set_inference_detail(self, text: str) -> None:
        if not hasattr(self, "infer_detail_text"):
            return
        self.infer_detail_text.configure(state=tk.NORMAL)
        self.infer_detail_text.delete("1.0", tk.END)
        self.infer_detail_text.insert("1.0", text)
        self.infer_detail_text.configure(state=tk.DISABLED)

    def _clear_inference_results(self, message: str = "尚未识别") -> None:
        self.infer_results = []
        self.infer_track_results = []
        self._infer_echo_index_by_iid = {}
        self._infer_track_index_by_iid = {}
        if hasattr(self, "infer_track_tree"):
            for iid in self.infer_track_tree.get_children():
                self.infer_track_tree.delete(iid)
        if hasattr(self, "infer_echo_tree"):
            for iid in self.infer_echo_tree.get_children():
                self.infer_echo_tree.delete(iid)
        self.infer_summary_var.set(message)
        self._set_inference_detail("")
        self._update_inference_start_state()

    def _update_inference_start_state(self) -> None:
        if not hasattr(self, "infer_start_button"):
            return
        normal_state = tk.DISABLED if self.infer_busy else tk.NORMAL
        for name in ("infer_load_checkpoint_button", "infer_load_data_button"):
            button = getattr(self, name, None)
            if button is not None:
                button.configure(state=normal_state)
        can_start = (not self.infer_busy) and self.infer_model is not None and bool(self.infer_records)
        self.infer_start_button.configure(state=tk.NORMAL if can_start else tk.DISABLED)
        export_state = tk.NORMAL if ((not self.infer_busy) and self.infer_results) else tk.DISABLED
        self.infer_export_json_button.configure(state=export_state)
        self.infer_export_csv_button.configure(state=export_state)

    def _set_inference_busy(self, busy: bool) -> None:
        self.infer_busy = bool(busy)
        self._update_inference_start_state()

    def load_inference_checkpoint(self) -> None:
        if self.infer_thread is not None and self.infer_thread.is_alive():
            return
        raw_path = self.infer_checkpoint_var.get().strip()
        if not raw_path:
            messagebox.showwarning("缺少权重", "请先选择 .pth/.pt 权重文件。")
            return
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            messagebox.showerror("权重不存在", str(path))
            return

        self._set_inference_busy(True)
        self.infer_weight_status_var.set("正在加载权重...")
        self.infer_status_var.set("正在加载识别权重...")
        self.status_var.set("正在加载识别权重...")

        def worker() -> None:
            try:
                device = resolve_device(self.infer_device_var.get())
                model, id_to_label, meta_feature_names = load_checkpoint(path, device)
            except Exception as exc:  # noqa: BLE001 - UI diagnostic
                self.after(0, lambda error=exc: self._finish_inference_checkpoint_error(error))
                return
            self.after(
                0,
                lambda: self._finish_inference_checkpoint_success(path, device, model, id_to_label, meta_feature_names),
            )

        self.infer_thread = threading.Thread(target=worker, daemon=True)
        self.infer_thread.start()

    def _finish_inference_checkpoint_error(self, exc: Exception) -> None:
        self.infer_model = None
        self.infer_device = None
        self.infer_device_name = ""
        self.infer_checkpoint_path = ""
        self._set_inference_busy(False)
        self.infer_weight_status_var.set("权重加载失败")
        self.infer_status_var.set("权重加载失败")
        self.status_var.set("识别权重加载失败")
        messagebox.showerror("权重加载失败", str(exc))

    def _finish_inference_checkpoint_success(
        self,
        path: Path,
        device: Any,
        model: Any,
        id_to_label: Mapping[int, str],
        meta_feature_names: Any,
    ) -> None:
        self.infer_model = model
        self.infer_device = device
        self.infer_device_name = self.infer_device_var.get()
        self.infer_id_to_label = {int(key): str(value) for key, value in id_to_label.items()}
        self.infer_meta_feature_names = list(meta_feature_names) if meta_feature_names else None
        self.infer_checkpoint_path = str(path)
        labels = ", ".join(_display_label(label) for _idx, label in sorted(self.infer_id_to_label.items()))
        meta_text = ", ".join(self.infer_meta_feature_names or META_FEATURE_NAMES)
        self._set_inference_busy(False)
        self.infer_weight_status_var.set(f"权重已加载: {path.name}；device={device}")
        self.infer_status_var.set(f"类别: {labels}\nmeta: {meta_text}")
        self.status_var.set("识别权重加载完成")

    def load_inference_data(self) -> None:
        if self.infer_thread is not None and self.infer_thread.is_alive():
            return
        raw_path = self.infer_data_var.get().strip()
        if not raw_path:
            messagebox.showwarning("缺少回波数据", "请先选择录制回波 .db 文件或目录。")
            return
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            messagebox.showerror("回波数据不存在", str(path))
            return

        self._set_inference_busy(True)
        self.infer_data_status_var.set("正在加载录制回波...")
        self.infer_status_var.set("正在解析录制回波数据...")
        self.status_var.set("正在解析录制回波数据...")
        self._clear_inference_results("数据加载中...")

        def worker() -> None:
            try:
                records = load_records(path, require_label=False)
            except Exception as exc:  # noqa: BLE001 - UI diagnostic
                self.after(0, lambda error=exc: self._finish_inference_data_error(error))
                return
            self.after(0, lambda: self._finish_inference_data_success(path, records))

        self.infer_thread = threading.Thread(target=worker, daemon=True)
        self.infer_thread.start()

    def _finish_inference_data_error(self, exc: Exception) -> None:
        self.infer_records = []
        self.infer_data_path = ""
        self._set_inference_busy(False)
        self.infer_data_status_var.set("回波数据加载失败")
        self.infer_status_var.set("回波数据加载失败")
        self.status_var.set("录制回波加载失败")
        self._clear_inference_results("数据加载失败")
        messagebox.showerror("回波数据加载失败", str(exc))

    def _finish_inference_data_success(self, path: Path, records: list[RadarSample]) -> None:
        self.infer_records = records
        self.infer_data_path = str(path)
        self._set_inference_busy(False)
        track_keys = {
            (rec.source_rowid, rec.source_track_save_id, rec.source_track_raw_id)
            for rec in records
        }
        self.infer_data_status_var.set(f"回波数据已加载: {len(records)} 条回波，{len(track_keys)} 条航迹")
        self.infer_status_var.set("可以开始识别")
        self.status_var.set("录制回波加载完成")
        self.infer_summary_var.set(
            f"数据: {path}\n"
            f"已加载回波: {len(records)} 条\n"
            f"航迹: {len(track_keys)} 条\n"
            f"点击“开始识别”运行当前权重。"
        )

    def start_inference(self) -> None:
        if self.infer_thread is not None and self.infer_thread.is_alive():
            return
        if self.infer_model is None or self.infer_device is None:
            messagebox.showwarning("权重未加载", "请先点击“加载权重”。")
            return
        if not self.infer_records:
            messagebox.showwarning("回波数据未加载", "请先点击“加载录制回波”。")
            return
        if str(Path(self.infer_checkpoint_var.get()).expanduser().resolve()) != self.infer_checkpoint_path:
            messagebox.showwarning("权重已变更", "权重路径已修改，请重新点击“加载权重”。")
            return
        if self.infer_device_name != self.infer_device_var.get():
            messagebox.showwarning("device 已变更", "device 已修改，请重新点击“加载权重”。")
            return
        if str(Path(self.infer_data_var.get()).expanduser().resolve()) != self.infer_data_path:
            messagebox.showwarning("数据已变更", "回波数据路径已修改，请重新点击“加载录制回波”。")
            return
        try:
            batch_size = int(self.infer_batch_size_var.get())
            if batch_size <= 0:
                raise ValueError("batch 必须大于 0")
        except Exception as exc:  # noqa: BLE001 - UI validation
            messagebox.showerror("batch 参数错误", str(exc))
            return

        self._set_inference_busy(True)
        self._clear_inference_results("识别中...")
        self.infer_status_var.set(f"正在识别 0/{len(self.infer_records)}")
        self.status_var.set("正在进行回波识别...")

        def progress(done: int, total: int) -> None:
            self.after(0, self.infer_status_var.set, f"正在识别 {done}/{total}")

        def worker() -> None:
            try:
                results = infer_records(
                    self.infer_records,
                    self.infer_model,
                    self.infer_id_to_label,
                    self.infer_meta_feature_names,
                    self.infer_device,
                    batch_size=batch_size,
                    progress_callback=progress,
                )
                track_results = aggregate_track_results(results)
            except Exception as exc:  # noqa: BLE001 - UI diagnostic
                self.after(0, lambda error=exc: self._finish_inference_error(error))
                return
            self.after(0, lambda: self._finish_inference_success(results, track_results))

        self.infer_thread = threading.Thread(target=worker, daemon=True)
        self.infer_thread.start()

    def _finish_inference_error(self, exc: Exception) -> None:
        self._set_inference_busy(False)
        self.infer_status_var.set("识别失败")
        self.status_var.set("回波识别失败")
        self.infer_summary_var.set("识别失败")
        messagebox.showerror("回波识别失败", str(exc))

    def _finish_inference_success(self, results: list[dict[str, Any]], track_results: list[dict[str, Any]]) -> None:
        self.infer_results = results
        self.infer_track_results = track_results
        self._populate_inference_results()
        self._set_inference_busy(False)
        self.infer_status_var.set("识别完成")
        self.status_var.set(f"回波识别完成: {len(track_results)} 条航迹，{len(results)} 条回波")

    def _populate_inference_results(self) -> None:
        for iid in self.infer_track_tree.get_children():
            self.infer_track_tree.delete(iid)
        for iid in self.infer_echo_tree.get_children():
            self.infer_echo_tree.delete(iid)
        self._infer_track_index_by_iid = {}
        self._infer_echo_index_by_iid = {}

        for idx, item in enumerate(self.infer_track_results[:TREE_PREVIEW_LIMIT]):
            iid = f"track_{idx}"
            self._infer_track_index_by_iid[iid] = idx
            self.infer_track_tree.insert(
                "",
                tk.END,
                iid=iid,
                values=(
                    idx + 1,
                    _format_optional_int(item.get("source_rowid")),
                    _format_optional_int(item.get("track_save_id")),
                    _format_optional_int(item.get("track_raw_id")),
                    item.get("echo_count", 0),
                    _display_label(item.get("pred_label")),
                    _format_percent(item.get("score")),
                    _format_range_span(item),
                ),
                tags=("odd" if idx % 2 else "even",),
            )

        for idx, item in enumerate(self.infer_results[:TREE_PREVIEW_LIMIT]):
            iid = f"echo_{idx}"
            self._infer_echo_index_by_iid[iid] = idx
            self.infer_echo_tree.insert(
                "",
                tk.END,
                iid=iid,
                values=(
                    idx + 1,
                    _format_optional_int(item.get("source_rowid")),
                    _format_optional_int(item.get("track_save_id")),
                    _format_optional_int(item.get("track_point_index")),
                    _format_optional_int(item.get("echo_index")),
                    f"{float(item.get('range_m', 0.0)):.1f}",
                    _display_label(item.get("pred_label")),
                    _format_percent(item.get("score")),
                    _format_probability_list(dict(item.get("probabilities", {})), limit=3),
                ),
                tags=("odd" if idx % 2 else "even",),
            )

        track_counts = Counter(_display_label(item.get("pred_label")) for item in self.infer_track_results)
        echo_counts = Counter(_display_label(item.get("pred_label")) for item in self.infer_results)
        self.infer_summary_var.set(
            f"权重: {self.infer_checkpoint_path}\n"
            f"数据: {self.infer_data_path}\n"
            f"航迹识别: {len(self.infer_track_results)} 条；回波识别: {len(self.infer_results)} 条\n"
            f"航迹结果统计: {dict(track_counts.most_common())}\n"
            f"回波结果统计: {dict(echo_counts.most_common())}\n"
            f"列表预览: 前 {min(len(self.infer_results), TREE_PREVIEW_LIMIT)} 条回波"
        )
        self._set_inference_detail("选择一条航迹或回波查看详细概率；双击回波可跳转到波形查看。")

    def on_inference_track_select(self, _event: tk.Event) -> None:
        selection = self.infer_track_tree.selection()
        if not selection:
            return
        index = self._infer_track_index_by_iid.get(selection[0])
        if index is None or index >= len(self.infer_track_results):
            return
        item = self.infer_track_results[index]
        lines = [
            f"航迹序号: {index + 1}",
            f"rowid: {item.get('source_rowid')}",
            f"保存航迹: {item.get('track_save_id')}",
            f"原始航迹: {item.get('track_raw_id')}",
            f"回波数: {item.get('echo_count')}",
            f"点迹数: {item.get('track_point_count')}",
            f"识别结果: {_display_label(item.get('pred_label'))}",
            f"置信度: {_format_percent(item.get('score'))}",
            f"距离: {_format_range_span(item)}",
            "",
            "平均概率:",
            _format_probability_list(dict(item.get("probabilities", {}))),
        ]
        self._set_inference_detail("\n".join(lines))

    def on_inference_echo_select(self, _event: tk.Event) -> None:
        selection = self.infer_echo_tree.selection()
        if not selection:
            return
        index = self._infer_echo_index_by_iid.get(selection[0])
        if index is None or index >= len(self.infer_results):
            return
        item = self.infer_results[index]
        lines = [
            f"回波序号: {index + 1}",
            f"sample_id: {item.get('sample_id', '')}",
            f"rowid: {item.get('source_rowid')}",
            f"保存航迹: {item.get('track_save_id')}",
            f"原始航迹: {item.get('track_raw_id')}",
            f"点迹: {item.get('track_point_index')}",
            f"回波: {item.get('echo_index')}",
            f"距离: {float(item.get('range_m', 0.0)):.3f} m",
            f"识别结果: {_display_label(item.get('pred_label'))}",
            f"置信度: {_format_percent(item.get('score'))}",
            "",
            "概率:",
            _format_probability_list(dict(item.get("probabilities", {}))),
        ]
        self._set_inference_detail("\n".join(lines))

    def _selected_inference_echo_index(self) -> int | None:
        echo_selection = self.infer_echo_tree.selection()
        if echo_selection:
            index = self._infer_echo_index_by_iid.get(echo_selection[0])
            if index is not None:
                return index
        track_selection = self.infer_track_tree.selection()
        if not track_selection:
            return None
        track_index = self._infer_track_index_by_iid.get(track_selection[0])
        if track_index is None or track_index >= len(self.infer_track_results):
            return None
        track = self.infer_track_results[track_index]
        for idx, item in enumerate(self.infer_results):
            if (
                item.get("source_rowid") == track.get("source_rowid")
                and item.get("track_save_id") == track.get("track_save_id")
                and item.get("track_raw_id") == track.get("track_raw_id")
            ):
                return idx
        return None

    def open_selected_inference_echo(self, _event: tk.Event | None = None) -> None:
        index = self._selected_inference_echo_index()
        if index is None or index >= len(self.infer_records):
            messagebox.showwarning("未选择回波", "请先在“回波明细”中选择一条回波。")
            return
        self.records = list(self.infer_records)
        self.current_index = 0 if self.records else -1
        self.path_var.set(self.infer_data_path)
        self.no_label_var.set(True)
        self._populate_summary(self.infer_data_path)
        self.refresh_range_distribution(show_errors=False)
        self._populate_tree()
        if hasattr(self, "notebook") and hasattr(self, "viewer_tab"):
            self.notebook.select(self.viewer_tab)
        self.show_record(index)

    def _inference_export_payload(self) -> dict[str, Any]:
        return {
            "checkpoint": self.infer_checkpoint_path,
            "input": self.infer_data_path,
            "track_results": self.infer_track_results,
            "echo_results": self.infer_results,
        }

    def export_inference_json(self) -> None:
        if not self.infer_results:
            messagebox.showwarning("没有结果", "请先完成一次回波识别。")
            return
        default_name = "回波识别结果.json"
        if self.infer_data_path:
            default_name = f"{Path(self.infer_data_path).stem}_识别结果.json"
        path = filedialog.asksaveasfilename(
            title="导出识别结果 JSON",
            defaultextension=".json",
            initialfile=default_name,
            filetypes=[("JSON", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        output_path = Path(path).expanduser().resolve()
        output_path.write_text(json.dumps(self._inference_export_payload(), ensure_ascii=False, indent=2), encoding="utf-8")
        self.status_var.set(f"识别结果已导出: {output_path}")

    def export_inference_csv(self) -> None:
        if not self.infer_results:
            messagebox.showwarning("没有结果", "请先完成一次回波识别。")
            return
        default_name = "回波识别明细.csv"
        if self.infer_data_path:
            default_name = f"{Path(self.infer_data_path).stem}_识别明细.csv"
        path = filedialog.asksaveasfilename(
            title="导出识别明细 CSV",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        labels: list[str] = []
        for item in self.infer_results:
            for label in dict(item.get("probabilities", {})):
                if label not in labels:
                    labels.append(label)
        fieldnames = [
            "sample_id",
            "source_rowid",
            "track_save_id",
            "track_raw_id",
            "track_point_index",
            "echo_index",
            "range_m",
            "pred_id",
            "pred_label",
            "score",
            *[f"prob_{label}" for label in labels],
        ]
        output_path = Path(path).expanduser().resolve()
        with output_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for item in self.infer_results:
                probabilities = dict(item.get("probabilities", {}))
                row = {field: item.get(field, "") for field in fieldnames}
                row["source_rowid"] = item.get("source_rowid", "")
                row["track_save_id"] = item.get("track_save_id", "")
                row["track_raw_id"] = item.get("track_raw_id", "")
                row["track_point_index"] = item.get("track_point_index", "")
                row["echo_index"] = item.get("echo_index", "")
                for label in labels:
                    row[f"prob_{label}"] = probabilities.get(label, 0.0)
                writer.writerow(row)
        self.status_var.set(f"识别明细已导出: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open an interactive DClsEcho dataset workbench.")
    parser.add_argument("data_path", nargs="?", default="", help="optional dataset path to load on startup")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = EchoDatasetViewer(initial_path=args.data_path)
    app.mainloop()


if __name__ == "__main__":
    main()
