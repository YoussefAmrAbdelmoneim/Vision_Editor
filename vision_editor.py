import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import time
import os
import threading

try:
    from pyzbar import pyzbar as _pyzbar
    PYZBAR_OK = True
except Exception:
    PYZBAR_OK = False

_cv_qr = cv2.QRCodeDetector()

BG       = "#0d0f14"
PANEL    = "#141720"
ACCENT1  = "#00d4ff"
ACCENT2  = "#ff6b35"
ACCENT3  = "#7c3aed"
TEXT     = "#e2e8f0"
TEXT_DIM = "#64748b"
CARD     = "#1e2333"
BORDER   = "#2a3040"
SUCCESS  = "#22c55e"
WARNING  = "#f59e0b"

FONT_H1   = ("Segoe UI", 18, "bold")
FONT_H2   = ("Segoe UI", 13, "bold")
FONT_BODY = ("Segoe UI", 10)
FONT_MONO = ("Consolas", 9)
FONT_TINY = ("Segoe UI", 8)


def round_rect(canvas, x1, y1, x2, y2, r=10, **kwargs):
    pts = [x1+r,y1, x2-r,y1, x2,y1, x2,y1+r, x2,y2-r, x2,y2,
           x2-r,y2, x1+r,y2, x1,y2, x1,y2-r, x1,y1+r, x1,y1]
    return canvas.create_polygon(pts, smooth=True, **kwargs)


class Tooltip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text   = text
        self.tip    = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _=None):
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, background="#1e2333",
                 foreground=ACCENT1, relief="flat",
                 font=FONT_TINY, padx=8, pady=4).pack()

    def hide(self, _=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


class ImagePanel(tk.Frame):
    def __init__(self, parent, label, **kw):
        super().__init__(parent, bg=CARD, **kw)
        self.label_text = label
        self._build()
        self.photo = None

    def _build(self):
        hdr = tk.Frame(self, bg=CARD)
        hdr.pack(fill="x", padx=10, pady=(8, 0))
        tk.Label(hdr, text=self.label_text, font=FONT_H2,
                 fg=ACCENT1, bg=CARD).pack(side="left")

        self.img_canvas = tk.Canvas(self, bg="#0a0b0f", highlightthickness=0,
                                    width=420, height=300)
        self.img_canvas.pack(padx=10, pady=(6, 4), fill="both", expand=True)
        self.img_canvas.create_text(210, 150, text="No Image Loaded",
                                    fill=TEXT_DIM, font=("Segoe UI", 12),
                                    tags="placeholder")

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=10)

        hist_hdr = tk.Frame(self, bg=CARD)
        hist_hdr.pack(fill="x", padx=10, pady=(4, 0))
        tk.Label(hist_hdr, text="Histogram", font=("Segoe UI", 9, "bold"),
                 fg=TEXT_DIM, bg=CARD).pack(side="left")

        self.fig, self.ax = plt.subplots(figsize=(4.2, 1.6), facecolor="#0a0b0f")
        self.ax.set_facecolor("#0a0b0f")
        self.ax.tick_params(colors=TEXT_DIM, labelsize=6)
        for spine in self.ax.spines.values():
            spine.set_color(BORDER)
        self.canvas_hist = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas_hist.get_tk_widget().pack(padx=10, pady=(2, 10),
                                              fill="x", expand=False)

    def show_image(self, cv_img):
        if cv_img is None:
            return
        self.img_canvas.delete("placeholder")
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB) if len(cv_img.shape) == 3 \
            else cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        pil = Image.fromarray(rgb)
        self.img_canvas.update_idletasks()
        cw = self.img_canvas.winfo_width()
        ch = self.img_canvas.winfo_height()
        if cw < 10: cw = 420
        if ch < 10: ch = 300
        pil.thumbnail((cw - 4, ch - 4), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(pil)
        self.img_canvas.delete("img")
        self.img_canvas.create_image(cw // 2, ch // 2, anchor="center",
                                    image=self.photo, tags="img")

    def show_image_zoomed(self, cv_img):
        if cv_img is None:
            return
        self.img_canvas.delete("placeholder")
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB) if len(cv_img.shape) == 3 \
            else cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        self.img_canvas.update_idletasks()
        cw = self.img_canvas.winfo_width() or 420
        ch = self.img_canvas.winfo_height() or 300
        ih, iw = cv_img.shape[:2]
        cx, cy = iw // 2, ih // 2
        x1 = max(0, cx - cw // 2)
        y1 = max(0, cy - ch // 2)
        x2 = min(iw, x1 + cw)
        y2 = min(ih, y1 + ch)
        crop = rgb[y1:y2, x1:x2]
        pil  = Image.fromarray(crop)
        self.photo = ImageTk.PhotoImage(pil)
        self.img_canvas.delete("img")
        self.img_canvas.create_image(0, 0, anchor="nw",
                                    image=self.photo, tags="img")

    def show_histogram(self, cv_img):
        if cv_img is None:
            return
        self.ax.clear()
        self.ax.set_facecolor("#0a0b0f")
        if len(cv_img.shape) == 2:
            hist = cv2.calcHist([cv_img], [0], None, [256], [0, 256])
            self.ax.fill_between(range(256), hist[:, 0], alpha=0.7, color=ACCENT1)
            self.ax.plot(hist[:, 0], color=ACCENT1, linewidth=0.6)
        else:
            for color, ch in [(ACCENT2, 0), ('#22c55e', 1), (ACCENT1, 2)]:
                hist = cv2.calcHist([cv_img], [ch], None, [256], [0, 256])
                self.ax.fill_between(range(256), hist[:, 0], alpha=0.35, color=color)
                self.ax.plot(hist[:, 0], color=color, linewidth=0.7)
        self.ax.set_xlim(0, 255)
        self.ax.set_xticks([0, 64, 128, 192, 255])
        self.ax.tick_params(colors=TEXT_DIM, labelsize=6)
        for spine in self.ax.spines.values():
            spine.set_color(BORDER)
        self.fig.tight_layout(pad=0.3)
        self.canvas_hist.draw()

    def update(self, cv_img):
        self.show_image(cv_img)
        self.show_histogram(cv_img)


class StatCard(tk.Frame):
    def __init__(self, parent, title, value="—", accent=ACCENT1, **kw):
        super().__init__(parent, bg=CARD, **kw)
        tk.Frame(self, bg=accent, width=3).pack(side="left", fill="y")
        inner = tk.Frame(self, bg=CARD)
        inner.pack(side="left", padx=10, pady=8)
        tk.Label(inner, text=title, font=FONT_TINY, fg=TEXT_DIM, bg=CARD).pack(anchor="w")
        self.val_lbl = tk.Label(inner, text=value,
                                font=("Segoe UI", 14, "bold"), fg=accent, bg=CARD)
        self.val_lbl.pack(anchor="w")

    def set(self, value, accent=None):
        self.val_lbl.config(text=value)
        if accent:
            self.val_lbl.config(fg=accent)


def build_gamma_lut(gamma: float) -> np.ndarray:
    inv = 1.0 / gamma
    return np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype="uint8")


def hist_eq_color_safe(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    return cv2.equalizeHist(img)


def clahe_enhance(img: np.ndarray, clip_limit: float = 3.0,
                  tile: tuple = (8, 8)) -> np.ndarray:
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    if len(img.shape) == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cl.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cl.apply(img)


def sobel_magnitude(img: np.ndarray):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    gx   = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy   = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag  = np.sqrt(gx**2 + gy**2)
    mag  = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    thresh = 30
    stats = {
        "gx_px":  int(np.count_nonzero(cv2.convertScaleAbs(gx)  > thresh)),
        "gy_px":  int(np.count_nonzero(cv2.convertScaleAbs(gy)  > thresh)),
        "mag_px": int(np.count_nonzero(mag > thresh)),
        "thresh": thresh,
    }
    return cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR), stats


def canny_auto(img: np.ndarray):
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi  = int(otsu * 0.5), int(otsu)
    return cv2.Canny(blurred, lo, hi), lo, hi


def rotate_full_canvas(image: np.ndarray, angle: float) -> np.ndarray:
    h, w   = image.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M      = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos    = abs(M[0, 0])
    sin    = abs(M[0, 1])
    new_w  = int(h * sin + w * cos)
    new_h  = int(h * cos + w * sin)
    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy
    return cv2.warpAffine(image, M, (new_w, new_h))


def psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    mse = np.mean((original.astype(float) - reconstructed.astype(float)) ** 2)
    return float("inf") if mse == 0 else 20.0 * np.log10(255.0 / np.sqrt(mse))


def zoom_with_psnr(img: np.ndarray, scale: float, interp_flag: int):
    h, w   = img.shape[:2]
    zoomed = cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp_flag)
    back   = cv2.resize(zoomed, (w, h), interpolation=interp_flag)
    return zoomed, psnr(img, back)


def add_salt_pepper_noise(img: np.ndarray, density: float = 0.02) -> np.ndarray:
    noisy = img.copy()
    h, w  = img.shape[:2]
    n     = int(h * w * density)
    for val in (255, 0):
        ys = np.random.randint(0, h, n)
        xs = np.random.randint(0, w, n)
        noisy[ys, xs] = val
    return noisy


def add_gaussian_noise(img: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    noise = np.random.normal(0, sigma, img.shape).astype("float32")
    return np.clip(img.astype("float32") + noise, 0, 255).astype("uint8")


def add_speckle_noise(img: np.ndarray, amount: float = 0.1) -> np.ndarray:
    noise = np.random.randn(*img.shape) * amount
    return np.clip(img.astype("float32") * (1 + noise), 0, 255).astype("uint8")


def unsharp_mask(img: np.ndarray, sigma: float = 1.0,
                 strength: float = 1.5) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + strength, blurred, -strength, 0)


def pencil_sketch(img: np.ndarray):
    gray_sk, color_sk = cv2.pencilSketch(
        img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return cv2.cvtColor(gray_sk, cv2.COLOR_GRAY2BGR), color_sk


def cartoonify(img: np.ndarray) -> np.ndarray:
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_b  = cv2.medianBlur(gray, 7)
    edges   = cv2.adaptiveThreshold(gray_b, 255,
                                    cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 9, 9)
    color   = cv2.bilateralFilter(img, 9, 300, 300)
    edges_b = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(color, edges_b)


def hdr_effect(img: np.ndarray) -> np.ndarray:
    return cv2.detailEnhance(img, sigma_s=12, sigma_r=0.15)


def vignette(img: np.ndarray, strength: float = 0.5) -> np.ndarray:
    h, w = img.shape[:2]
    Y = cv2.getGaussianKernel(h, h * strength)
    X = cv2.getGaussianKernel(w, w * strength)
    mask = Y * X.T
    mask = mask / mask.max()
    result = img.astype("float32")
    for i in range(3):
        result[:, :, i] *= mask
    return np.clip(result, 0, 255).astype("uint8")


def glitch_effect(img: np.ndarray) -> np.ndarray:
    result = img.copy()
    h, w = img.shape[:2]
    for _ in range(12):
        y  = np.random.randint(0, h - 5)
        dh = np.random.randint(1, 5)
        dx = np.random.randint(-30, 30)
        if dx > 0:
            result[y:y+dh, dx:] = img[y:y+dh, :w-dx]
        elif dx < 0:
            result[y:y+dh, :w+dx] = img[y:y+dh, -dx:]
    b, g, r = cv2.split(result)
    shift = np.random.randint(2, 8)
    b = np.roll(b, shift, axis=1)
    r = np.roll(r, -shift, axis=1)
    return cv2.merge([b, g, r])


def pixelate(img: np.ndarray, block: int = 10) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // block, h // block), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def oil_painting(img: np.ndarray) -> np.ndarray:
    return cv2.xphoto.oilPainting(img, 7, 1) if hasattr(cv2, 'xphoto') and hasattr(cv2.xphoto, 'oilPainting') \
        else cv2.stylization(img, sigma_s=60, sigma_r=0.45)


def watercolor(img: np.ndarray) -> np.ndarray:
    return cv2.stylization(img, sigma_s=60, sigma_r=0.6)


def thermal_map(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def night_vision(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    enhanced = clahe_enhance(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), clip_limit=4.0)
    green_ch  = enhanced[:, :, 1]
    result = np.zeros_like(img)
    result[:, :, 1] = green_ch
    return result


def pencil_lines(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    inv  = cv2.bitwise_not(gray)
    blur = cv2.GaussianBlur(inv, (21, 21), 0)
    blend = cv2.divide(gray, cv2.bitwise_not(blur), scale=256.0)
    return cv2.cvtColor(blend, cv2.COLOR_GRAY2BGR)


def confidence_for_task(task: str, detections: int, extra: float = 0.0) -> float:
    if task == "Face Detection":
        return min(100.0, detections * 25.0)
    elif task == "QR / Barcode Reader":
        return 100.0 if detections > 0 else 0.0
    elif task == "Object Contours":
        return min(100.0, detections * 5.0)
    elif task == "Text (OCR Detect)":
        return min(100.0, detections * 10.0)
    return 0.0


class CameraWindow(tk.Toplevel):
    def __init__(self, parent, on_capture=None):
        super().__init__(parent)
        self.title("Live Camera — Vision Editor")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.on_capture = on_capture

        self.cap          = None
        self.running      = False
        self._frame       = None
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self._eye_cascade  = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml")
        self._smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_smile.xml")
        self._detection_mode = tk.StringVar(value="Face + Eyes")
        self._filter_mode    = tk.StringVar(value="None")
        self._show_fps       = tk.BooleanVar(value=True)
        self._face_count_var = tk.StringVar(value="Faces: 0")
        self._fps_var        = tk.StringVar(value="FPS: —")
        self._prev_time      = 0

        self._build()
        self._open_camera()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build(self):
        toolbar = tk.Frame(self, bg=PANEL)
        toolbar.pack(fill="x", padx=8, pady=(8, 4))

        tk.Label(toolbar, text="📷  CAMERA MODE", font=FONT_H2,
                 fg=ACCENT1, bg=PANEL).pack(side="left", padx=8)

        self.face_lbl = tk.Label(toolbar, textvariable=self._face_count_var,
                                 font=("Segoe UI", 10, "bold"),
                                 fg=SUCCESS, bg=PANEL)
        self.face_lbl.pack(side="left", padx=16)

        self.fps_lbl = tk.Label(toolbar, textvariable=self._fps_var,
                                font=FONT_TINY, fg=TEXT_DIM, bg=PANEL)
        self.fps_lbl.pack(side="left", padx=8)

        tk.Checkbutton(toolbar, text="Show FPS", variable=self._show_fps,
                       bg=PANEL, fg=TEXT, selectcolor=CARD,
                       activebackground=PANEL, font=FONT_TINY).pack(side="left", padx=6)

        tk.Button(toolbar, text="📸  Capture",
                  command=self._capture,
                  bg=ACCENT1, fg=BG, font=("Segoe UI", 9, "bold"),
                  relief="flat", padx=10, pady=4, cursor="hand2"
                  ).pack(side="right", padx=8)

        tk.Button(toolbar, text="⏹  Stop",
                  command=self._on_close,
                  bg=ACCENT2, fg="white", font=FONT_BODY,
                  relief="flat", padx=10, pady=4, cursor="hand2"
                  ).pack(side="right", padx=4)

        opts_row = tk.Frame(self, bg=BG)
        opts_row.pack(fill="x", padx=8, pady=4)

        tk.Label(opts_row, text="Detection:", font=FONT_TINY, fg=TEXT_DIM, bg=BG).pack(side="left", padx=4)
        for mode in ["None", "Face Only", "Face + Eyes", "Face + Smile", "QR Code"]:
            tk.Radiobutton(opts_row, text=mode, variable=self._detection_mode,
                           value=mode, bg=BG, fg=TEXT, selectcolor=CARD,
                           activebackground=BG, font=FONT_TINY, cursor="hand2"
                           ).pack(side="left", padx=4)

        tk.Label(opts_row, text="  Filter:", font=FONT_TINY, fg=TEXT_DIM, bg=BG).pack(side="left", padx=4)
        for f in ["None", "Grayscale", "Thermal", "Night Vision", "Cartoon", "Sketch"]:
            tk.Radiobutton(opts_row, text=f, variable=self._filter_mode,
                           value=f, bg=BG, fg=TEXT, selectcolor=CARD,
                           activebackground=BG, font=FONT_TINY, cursor="hand2"
                           ).pack(side="left", padx=3)

        self.cam_canvas = tk.Canvas(self, bg="#0a0b0f", highlightthickness=0,
                                    width=800, height=500)
        self.cam_canvas.pack(padx=8, pady=(4, 8), fill="both", expand=True)
        self.cam_canvas.create_text(400, 250, text="Opening camera…",
                                    fill=TEXT_DIM, font=("Segoe UI", 14),
                                    tags="msg")

    def _open_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cam_canvas.delete("msg")
            self.cam_canvas.create_text(400, 250,
                text="No camera found.\nConnect a webcam and retry.",
                fill=ACCENT2, font=("Segoe UI", 13), tags="msg")
            return
        self.running = True
        threading.Thread(target=self._read_loop, daemon=True).start()
        self._render_loop()

    def _read_loop(self):
        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self._frame = frame
            time.sleep(0.01)

    def _render_loop(self):
        if not self.running:
            return
        frame = self._frame
        if frame is not None:
            display = self._process_frame(frame.copy())
            self._show_frame(display)
        self.after(30, self._render_loop)

    def _process_frame(self, frame):
        filt = self._filter_mode.get()
        if filt == "Grayscale":
            frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        elif filt == "Thermal":
            frame = thermal_map(frame)
        elif filt == "Night Vision":
            frame = night_vision(frame)
        elif filt == "Cartoon":
            frame = cartoonify(frame)
        elif filt == "Sketch":
            frame = pencil_lines(frame)

        mode = self._detection_mode.get()
        face_count = 0

        if mode != "None" and mode != "QR Code":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            eq   = cv2.equalizeHist(gray)
            faces = self._face_cascade.detectMultiScale(
                eq, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            face_count = len(faces)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 180), 2)
                cv2.putText(frame, f"Face #{face_count}", (x, y-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1)
                roi_gray  = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]

                if mode == "Face + Eyes":
                    eyes = self._eye_cascade.detectMultiScale(
                        roi_gray, scaleFactor=1.1, minNeighbors=10)
                    for (ex, ey, ew, eh) in eyes:
                        cv2.rectangle(roi_color, (ex, ey),
                                      (ex+ew, ey+eh), (0, 200, 255), 1)

                elif mode == "Face + Smile":
                    smiles = self._smile_cascade.detectMultiScale(
                        roi_gray, scaleFactor=1.8, minNeighbors=20)
                    for (sx, sy, sw, sh) in smiles:
                        cv2.rectangle(roi_color, (sx, sy),
                                      (sx+sw, sy+sh), (255, 200, 0), 1)
                        cv2.putText(frame, "😊", (x, y+h+16),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)

        elif mode == "QR Code":
            if PYZBAR_OK:
                decoded = _pyzbar.decode(frame)
                face_count = len(decoded)
                for obj in decoded:
                    pts = np.array([obj.polygon], dtype="int32")
                    cv2.polylines(frame, pts, True, (0, 220, 255), 2)
                    cv2.putText(frame, obj.data.decode("utf-8"),
                                (obj.rect.left, obj.rect.top - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)
            else:
                data, pts, _ = _cv_qr.detectAndDecode(frame)
                if data and pts is not None:
                    face_count = 1
                    pts_int = pts.astype(int).reshape(-1, 1, 2)
                    cv2.polylines(frame, [pts_int], True, (0, 220, 255), 2)
                    x, y = pts_int[0][0]
                    cv2.putText(frame, data, (int(x), int(y)-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)

        label = "QR Codes" if mode == "QR Code" else "Faces"
        self._face_count_var.set(f"{label}: {face_count}")

        now = time.time()
        fps = 1.0 / (now - self._prev_time) if self._prev_time else 0.0
        self._prev_time = now
        if self._show_fps.get():
            self._fps_var.set(f"FPS: {fps:.1f}")
            cv2.putText(frame, f"FPS: {fps:.1f}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 212, 255), 1)

        return frame

    def _show_frame(self, frame):
        self.cam_canvas.delete("msg")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        self.cam_canvas.update_idletasks()
        cw = self.cam_canvas.winfo_width() or 800
        ch = self.cam_canvas.winfo_height() or 500
        pil.thumbnail((cw, ch), Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(pil)
        self.cam_canvas.delete("frame")
        self.cam_canvas.create_image(cw // 2, ch // 2, anchor="center",
                                     image=self._photo, tags="frame")

    def _capture(self):
        if self._frame is not None and self.on_capture:
            self.on_capture(self._frame.copy())
            self._log_flash()

    def _log_flash(self):
        overlay = tk.Frame(self, bg="white")
        overlay.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.after(80, overlay.destroy)

    def _on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.destroy()


class VisionEditor(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Vision Editor  ·  O6U FCIS")
        self.configure(bg=BG)
        self.state("zoomed")
        self.minsize(1100, 700)

        self.orig_img    = None
        self.proc_img    = None
        self.undo_stack  = []
        self.redo_stack  = []
        self._zoom_scale = 1.0
        self._batch_files = []
        self._build_ui()

    def _build_ui(self):
        self._build_header()
        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._build_sidebar(main)
        centre = tk.Frame(main, bg=BG)
        centre.pack(side="left", fill="both", expand=True, padx=6)
        self._build_image_area(centre)
        self._build_cv_panel(main)

    def _build_header(self):
        hdr = tk.Frame(self, bg=PANEL, pady=8)
        hdr.pack(fill="x", padx=8, pady=(8, 0))
        tk.Label(hdr, text="◈  VISION EDITOR", font=("Segoe UI", 20, "bold"),
                 fg=ACCENT1, bg=PANEL).pack(side="left", padx=16)
        sub = tk.Frame(hdr, bg=PANEL)
        sub.pack(side="left", padx=6)
        tk.Label(sub, text="Advanced Image Enhancement & Analysis",
                 font=("Segoe UI", 9), fg=TEXT_DIM, bg=PANEL).pack(anchor="w")
        self.status_var = tk.StringVar(value="Ready")
        sf = tk.Frame(hdr, bg="#0d2a36")
        sf.pack(side="right", padx=16, ipadx=10, ipady=4)
        tk.Label(sf, text="●", fg=SUCCESS, bg="#0d2a36",
                 font=("Segoe UI", 9)).pack(side="left", padx=(6, 2))
        tk.Label(sf, textvariable=self.status_var,
                 font=FONT_TINY, fg=TEXT, bg="#0d2a36").pack(side="left", padx=(0, 6))

    def _build_sidebar(self, parent):
        outer = tk.Frame(parent, bg=PANEL, width=220)
        outer.pack(side="left", fill="y", pady=6)
        outer.pack_propagate(False)
        cvs = tk.Canvas(outer, bg=PANEL, highlightthickness=0, width=218)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=cvs.yview)
        sb = tk.Frame(cvs, bg=PANEL)
        sb.bind("<Configure>",
                lambda e: cvs.configure(scrollregion=cvs.bbox("all")))
        cvs.create_window((0, 0), window=sb, anchor="nw")
        cvs.configure(yscrollcommand=scrollbar.set)
        cvs.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        cvs.bind_all("<MouseWheel>",
                     lambda e: cvs.yview_scroll(int(-1*(e.delta/120)), "units"))

        self._section(sb, "FILE")
        self._btn(sb, "⬆  Upload Image",       self.load_image,          ACCENT1)
        self._btn(sb, "📷  Camera Mode",         self.open_camera,         ACCENT1)
        self._btn(sb, "📂  Batch Process",        self.batch_process,       TEXT_DIM)
        self._btn(sb, "💾  Save Result",          self.save_image,          TEXT_DIM)
        self._btn(sb, "💾  Save All Versions",    self.save_comparison,     TEXT_DIM)
        self._btn(sb, "↩  Undo",                 self.undo,                TEXT_DIM)
        self._btn(sb, "↪  Redo",                 self.redo,                TEXT_DIM)
        self._btn(sb, "⟳  Reset Original",       self.reset,               TEXT_DIM)

        self._section(sb, "POINT OPERATIONS")
        self._slider(sb, "Brightness", -100, 100, 0, self._on_brightness, "brightness")
        self._slider(sb, "Contrast",     0,   3,  1, self._on_contrast,   "contrast",
                     resolution=0.05)
        self._slider(sb, "Saturation",   0,   3,  1, self._on_saturation, "saturation",
                     resolution=0.05)
        self._slider(sb, "Hue Shift",  -90,  90,  0, self._on_hue,        "hue")

        self._section(sb, "ENHANCEMENT")
        self._btn(sb, "⊞  Histogram Equalization", self.hist_eq,   ACCENT3)
        self._btn(sb, "γ  Gamma Correction",        self.gamma_dlg, ACCENT3)
        self._btn(sb, "◐  CLAHE (Local EQ)",        self.clahe,     ACCENT3)
        self._btn(sb, "🔆  Unsharp Mask",            self.unsharp,   ACCENT3)
        self._btn(sb, "🌈  HDR Effect",              self.hdr,       ACCENT3)

        self._section(sb, "FILTERING")
        self._btn(sb, "∿  Gaussian Blur",        self.gaussian_blur, ACCENT2)
        self._btn(sb, "◫  Median Blur",          self.median_blur,   ACCENT2)
        self._btn(sb, "⌖  Bilateral Filter",     self.bilateral,     ACCENT2)
        self._btn(sb, "⌇  Sobel Edges",          self.sobel,         ACCENT2)
        self._btn(sb, "⌇  Canny Edges (Auto)",   self.canny,         ACCENT2)
        self._btn(sb, "⌁  Laplacian Sharpen",    self.sharpen,       ACCENT2)
        self._btn(sb, "◎  Box Blur",             self.box_blur,      ACCENT2)

        self._section(sb, "GEOMETRIC")
        self._btn(sb, "⊕  Zoom — Nearest",      lambda: self.zoom("nearest"),  TEXT)
        self._btn(sb, "⊕  Zoom — Bilinear",     lambda: self.zoom("bilinear"), TEXT)
        self._btn(sb, "⊕  Zoom — Bicubic",      lambda: self.zoom("bicubic"),  TEXT)
        self._btn(sb, "⊕  Zoom — Lanczos",      lambda: self.zoom("lanczos"),  TEXT)
        self._btn(sb, "↻  Rotate 90°",          self.rotate90,                 TEXT)
        self._btn(sb, "↻  Rotate (custom °)",   self.rotate_dlg,               TEXT)
        self._btn(sb, "↺  Flip Horizontal",     self.flip_h,                   TEXT)
        self._btn(sb, "↕  Flip Vertical",       self.flip_v,                   TEXT)
        self._btn(sb, "✂  Crop (center 50%)",   self.crop_center,              TEXT)
        self._btn(sb, "⤢  Resize…",             self.resize_dlg,               TEXT)
        self._btn(sb, "◱  Perspective Warp",    self.perspective_warp,         TEXT)

        self._section(sb, "COLOUR")
        self._btn(sb, "⬛  Grayscale",    self.to_gray,  SUCCESS)
        self._btn(sb, "⬜  Invert",       self.invert,   SUCCESS)
        self._btn(sb, "🌡  Sepia",        self.sepia,    SUCCESS)
        self._btn(sb, "⊠  Emboss",       self.emboss,   SUCCESS)
        self._btn(sb, "🌊  Thermal Map",  self.thermal,  SUCCESS)
        self._btn(sb, "🌙  Night Vision", self.night_vis, SUCCESS)
        self._btn(sb, "🎨  Watercolor",   self.water,    SUCCESS)

        self._section(sb, "ARTISTIC")
        self._btn(sb, "✏  Pencil Sketch (Gray)",  lambda: self.sketch("gray"),  WARNING)
        self._btn(sb, "✏  Pencil Sketch (Color)", lambda: self.sketch("color"), WARNING)
        self._btn(sb, "🎠  Cartoon Effect",        self.cartoon,                 WARNING)
        self._btn(sb, "✨  Glitch Effect",         self.glitch,                  WARNING)
        self._btn(sb, "⊞  Pixelate",              self.pixelate_dlg,            WARNING)
        self._btn(sb, "🌀  Vignette",              self.vignette_dlg,            WARNING)
        self._btn(sb, "📐  Pencil Lines",          self.pencil_lines_fn,         WARNING)

        self._section(sb, "TESTING TOOLS")
        self._btn(sb, "⊡  Salt & Pepper Noise", self.add_noise,        WARNING)
        self._btn(sb, "≋  Gaussian Noise",       self.add_gauss_noise,  WARNING)
        self._btn(sb, "≈  Speckle Noise",        self.add_speckle,      WARNING)
        Tooltip(self._btn(sb, "?  Noise Info",   self._noise_info,      TEXT_DIM),
                "Generate controlled noise to test filters")

    def _section(self, parent, title):
        f = tk.Frame(parent, bg=PANEL)
        f.pack(fill="x", padx=10, pady=(10, 2))
        tk.Label(f, text=title, font=("Segoe UI", 7, "bold"),
                 fg=TEXT_DIM, bg=PANEL).pack(side="left")
        tk.Frame(f, bg=BORDER, height=1).pack(side="left", fill="x",
                                               expand=True, padx=(6, 0))

    def _btn(self, parent, text, cmd, fg=TEXT):
        b = tk.Button(parent, text=text, command=cmd,
                      bg=CARD, fg=fg, activebackground=BORDER,
                      activeforeground=ACCENT1, relief="flat",
                      font=FONT_BODY, anchor="w", padx=12, pady=5,
                      cursor="hand2", highlightthickness=0)
        b.pack(fill="x", padx=8, pady=1)
        b.bind("<Enter>", lambda e, w=b: w.config(bg=BORDER))
        b.bind("<Leave>", lambda e, w=b: w.config(bg=CARD))
        return b

    def _slider(self, parent, label, from_, to, init, cmd, key, resolution=1):
        f = tk.Frame(parent, bg=PANEL)
        f.pack(fill="x", padx=10, pady=2)
        tk.Label(f, text=label, font=FONT_TINY, fg=TEXT, bg=PANEL).pack(side="left")
        var = tk.DoubleVar(value=init)
        setattr(self, f"_var_{key}", var)
        ttk.Scale(f, from_=from_, to=to, variable=var, orient="horizontal",
                  command=lambda v, c=cmd: c(float(v))
                  ).pack(side="right", fill="x", expand=True, padx=(6, 0))
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TScale", background=PANEL, troughcolor=BORDER,
                        sliderthickness=14, sliderrelief="flat")

    def _build_image_area(self, parent):
        panels = tk.Frame(parent, bg=BG)
        panels.pack(fill="both", expand=True)
        self.in_panel  = ImagePanel(panels, "◈ Input")
        self.in_panel.pack(side="left", fill="both", expand=True, padx=(0, 3))
        self.out_panel = ImagePanel(panels, "◈ Output")
        self.out_panel.pack(side="left", fill="both", expand=True, padx=(3, 0))

        stats = tk.Frame(parent, bg=BG)
        stats.pack(fill="x", pady=4)
        self.stat_size    = StatCard(stats, "Image Size",    accent=ACCENT1)
        self.stat_size.pack(side="left", padx=4, pady=2)
        self.stat_mean    = StatCard(stats, "Mean Value",    accent=ACCENT3)
        self.stat_mean.pack(side="left", padx=4, pady=2)
        self.stat_std     = StatCard(stats, "Std Dev",       accent=ACCENT2)
        self.stat_std.pack(side="left", padx=4, pady=2)
        self.stat_time    = StatCard(stats, "Process Time",  accent=WARNING)
        self.stat_time.pack(side="left", padx=4, pady=2)
        self.stat_psnr    = StatCard(stats, "PSNR (dB)",     accent=SUCCESS)
        self.stat_psnr.pack(side="left", padx=4, pady=2)
        self.stat_entropy = StatCard(stats, "Entropy (bits)", accent=ACCENT3)
        self.stat_entropy.pack(side="left", padx=4, pady=2)

    def _build_cv_panel(self, parent):
        cv_panel = tk.Frame(parent, bg=PANEL, width=285)
        cv_panel.pack(side="right", fill="y", pady=6)
        cv_panel.pack_propagate(False)
        tk.Label(cv_panel, text="◈  CV ANALYSIS", font=FONT_H2,
                 fg=ACCENT2, bg=PANEL).pack(pady=(12, 4), padx=12, anchor="w")
        self._section(cv_panel, "TASK")
        self.cv_task = tk.StringVar(value="Face Detection")
        for t in ["Face Detection", "QR / Barcode Reader",
                  "Object Contours", "Text (OCR Detect)"]:
            tk.Radiobutton(cv_panel, text=t, variable=self.cv_task,
                           value=t, bg=PANEL, fg=TEXT, selectcolor=CARD,
                           activebackground=PANEL, font=FONT_TINY,
                           cursor="hand2").pack(anchor="w", padx=16, pady=1)
        if not PYZBAR_OK:
            tk.Label(cv_panel,
                     text="⚠ pyzbar DLLs missing\n  QR uses OpenCV fallback",
                     font=FONT_TINY, fg=WARNING, bg=PANEL,
                     justify="left").pack(anchor="w", padx=20, pady=2)
        self._section(cv_panel, "RUN")
        self._btn(cv_panel, "▷  Run on Original",   self.run_cv_original,  ACCENT1)
        self._btn(cv_panel, "▶  Run on Processed",  self.run_cv_processed, SUCCESS)
        self._btn(cv_panel, "⚖  Full Comparison",   self.run_comparison,   ACCENT2)
        self._section(cv_panel, "RESULTS")
        tbl = tk.Frame(cv_panel, bg=CARD)
        tbl.pack(fill="x", padx=8, pady=4)
        for c, h in enumerate(["Metric", "Original", "Processed"]):
            tk.Label(tbl, text=h, font=("Segoe UI", 8, "bold"),
                     fg=ACCENT1, bg="#252d3d", padx=6, pady=4,
                     width=9).grid(row=0, column=c, sticky="ew", padx=1, pady=1)
        self.cv_rows = {}
        rows_def = [("Detections", "—", "—"),
                    ("Confidence", "—", "—"),
                    ("Avg Size",   "—", "—"),
                    ("Speed (ms)", "—", "—"),
                    ("Score Δ",    "—", "—")]
        for r, (label, v1, v2) in enumerate(rows_def, 1):
            tk.Label(tbl, text=label, font=FONT_TINY, fg=TEXT_DIM,
                     bg=CARD, padx=4, pady=3, anchor="w", width=9
                     ).grid(row=r, column=0, sticky="ew", padx=1, pady=1)
            lo = tk.Label(tbl, text=v1, font=FONT_TINY, fg=TEXT,
                          bg=CARD, padx=4, pady=3, width=9)
            lo.grid(row=r, column=1, sticky="ew", padx=1, pady=1)
            lp = tk.Label(tbl, text=v2, font=FONT_TINY, fg=TEXT,
                          bg=CARD, padx=4, pady=3, width=9)
            lp.grid(row=r, column=2, sticky="ew", padx=1, pady=1)
            self.cv_rows[label] = (lo, lp)
        self._section(cv_panel, "LOG")
        self.log_text = tk.Text(cv_panel, height=10, bg="#0a0b0f",
                                fg=TEXT_DIM, font=FONT_MONO,
                                relief="flat", state="disabled",
                                wrap="word", padx=6, pady=6)
        self.log_text.pack(fill="both", expand=True, padx=8, pady=(2, 8))
        self.log_text.tag_config("info",    foreground=ACCENT1)
        self.log_text.tag_config("success", foreground=SUCCESS)
        self.log_text.tag_config("warn",    foreground=WARNING)
        self.log_text.tag_config("err",     foreground=ACCENT2)

    def _log(self, msg, tag="info"):
        self.log_text.config(state="normal")
        self.log_text.insert("end", msg + "\n", tag)
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _set_status(self, msg):
        self.status_var.set(msg)
        self.update_idletasks()

    def _push_undo(self):
        if self.proc_img is not None:
            self.undo_stack.append(self.proc_img.copy())
            if len(self.undo_stack) > 30:
                self.undo_stack.pop(0)
            self.redo_stack.clear()

    def _refresh_output(self, img):
        self.proc_img = img
        self.out_panel.update(img)
        self._update_stats(img)

    def _update_stats(self, img):
        if img is None:
            return
        h, w = img.shape[:2]
        self.stat_size.set(f"{w} × {h} px")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        self.stat_mean.set(f"{gray.mean():.1f}")
        self.stat_std.set(f"{gray.std():.1f}")
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist_norm = hist / (hist.sum() + 1e-10)
        entropy = -np.sum(hist_norm * np.log2(hist_norm + 1e-10))
        self.stat_entropy.set(f"{entropy:.2f}")

    def _need_img(self, use_proc=True):
        img = self.proc_img if (use_proc and self.proc_img is not None) \
              else self.orig_img
        if img is None:
            messagebox.showwarning("No Image", "Please upload an image first.")
            return None
        return img

    def _timed(self, func, img):
        t0     = time.perf_counter()
        result = func(img)
        dt     = (time.perf_counter() - t0) * 1000
        self.stat_time.set(f"{dt:.1f} ms")
        return result, dt

    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"),
                       ("All", "*.*")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "Could not read the image.")
            return
        self._load_img_data(img, os.path.basename(path))

    def _load_img_data(self, img, name="captured"):
        self.orig_img = img.copy()
        self.proc_img = img.copy()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._zoom_scale = 1.0
        self.in_panel.update(img)
        self.out_panel.update(img)
        self._update_stats(img)
        self.stat_psnr.set("—")
        self._var_brightness.set(0)
        self._var_contrast.set(1)
        self._var_saturation.set(1)
        self._var_hue.set(0)
        self._log(f"Loaded: {name}  ({img.shape[1]}×{img.shape[0]})", "success")
        self._set_status(f"Loaded — {name}")

    def open_camera(self):
        CameraWindow(self, on_capture=lambda f: self._load_img_data(f, "camera_capture.png"))
        self._log("Camera window opened.", "info")

    def save_image(self):
        img = self._need_img()
        if img is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")])
        if path:
            cv2.imwrite(path, img)
            self._log(f"Saved → {os.path.basename(path)}", "success")

    def save_comparison(self):
        if self.orig_img is None or self.proc_img is None:
            messagebox.showwarning("No Image", "Load and process an image first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png")])
        if not path:
            return
        h = max(self.orig_img.shape[0], self.proc_img.shape[0])
        orig_r = cv2.resize(self.orig_img, (self.orig_img.shape[1], h))
        proc_r = cv2.resize(self.proc_img, (self.proc_img.shape[1], h))
        combined = np.hstack([orig_r, proc_r])
        cv2.imwrite(path, combined)
        self._log(f"Side-by-side comparison saved → {os.path.basename(path)}", "success")

    def batch_process(self):
        paths = filedialog.askopenfilenames(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp")])
        if not paths:
            return
        out_dir = filedialog.askdirectory(title="Select Output Folder")
        if not out_dir:
            return
        ops = ["hist_eq", "clahe", "gaussian_blur", "canny", "to_gray"]
        choice_win = tk.Toplevel(self)
        choice_win.title("Batch: Choose Operation")
        choice_win.configure(bg=CARD)
        choice_win.resizable(False, False)
        tk.Label(choice_win, text="Select operation for batch:",
                 font=FONT_H2, fg=ACCENT1, bg=CARD, pady=10, padx=20).pack()
        op_var = tk.StringVar(value=ops[0])
        for op in ops:
            tk.Radiobutton(choice_win, text=op.replace("_", " ").title(),
                           variable=op_var, value=op,
                           bg=CARD, fg=TEXT, selectcolor=PANEL,
                           font=FONT_BODY, cursor="hand2").pack(anchor="w", padx=30, pady=2)
        def run_batch():
            op = op_var.get()
            count = 0
            for p in paths:
                img = cv2.imread(p)
                if img is None:
                    continue
                if op == "hist_eq":
                    result = hist_eq_color_safe(img)
                elif op == "clahe":
                    result = clahe_enhance(img)
                elif op == "gaussian_blur":
                    result = cv2.GaussianBlur(img, (15, 15), 0)
                elif op == "canny":
                    edges, _, _ = canny_auto(img)
                    result = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
                elif op == "to_gray":
                    result = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                else:
                    result = img
                name = f"{op}_{os.path.basename(p)}"
                cv2.imwrite(os.path.join(out_dir, name), result)
                count += 1
            choice_win.destroy()
            self._log(f"Batch: {op} applied to {count} images → {out_dir}", "success")
        tk.Button(choice_win, text="Run Batch", command=run_batch,
                  bg=ACCENT1, fg=BG, font=FONT_BODY, relief="flat",
                  padx=16, pady=6, cursor="hand2").pack(pady=12)

    def undo(self):
        if not self.undo_stack:
            self._log("Nothing to undo.", "warn")
            return
        if self.proc_img is not None:
            self.redo_stack.append(self.proc_img.copy())
        self.proc_img = self.undo_stack.pop()
        self.out_panel.update(self.proc_img)
        self._update_stats(self.proc_img)
        self._log("Undo.", "info")

    def redo(self):
        if not self.redo_stack:
            self._log("Nothing to redo.", "warn")
            return
        self._push_undo()
        self.proc_img = self.redo_stack.pop()
        self.out_panel.update(self.proc_img)
        self._update_stats(self.proc_img)
        self._log("Redo.", "info")

    def reset(self):
        if self.orig_img is None:
            return
        self._push_undo()
        self._refresh_output(self.orig_img.copy())
        self._var_brightness.set(0)
        self._var_contrast.set(1)
        self._var_saturation.set(1)
        self._var_hue.set(0)
        self.stat_psnr.set("—")
        self._log("Reset to original.", "warn")

    def _on_brightness(self, val):
        if self.orig_img is None:
            return
        self._refresh_output(cv2.convertScaleAbs(
            self.orig_img,
            alpha=float(self._var_contrast.get()),
            beta=float(val)))

    def _on_contrast(self, val):
        if self.orig_img is None:
            return
        self._refresh_output(cv2.convertScaleAbs(
            self.orig_img,
            alpha=float(val),
            beta=float(self._var_brightness.get())))

    def _on_saturation(self, val):
        if self.orig_img is None:
            return
        hsv = cv2.cvtColor(self.orig_img, cv2.COLOR_BGR2HSV).astype("float32")
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(val), 0, 255)
        result = cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2BGR)
        self._refresh_output(result)

    def _on_hue(self, val):
        if self.orig_img is None:
            return
        hsv = cv2.cvtColor(self.orig_img, cv2.COLOR_BGR2HSV).astype("int32")
        hsv[:, :, 0] = (hsv[:, :, 0] + int(val)) % 180
        result = cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2BGR)
        self._refresh_output(result)

    def hist_eq(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        t0     = time.perf_counter()
        result = hist_eq_color_safe(img)
        dt     = (time.perf_counter()-t0)*1000
        self.stat_time.set(f"{dt:.1f} ms")
        self._refresh_output(result)
        self._log("Histogram Equalization (YUV Y-channel).", "success")

    def gamma_dlg(self):
        img = self._need_img()
        if img is None:
            return
        dlg = tk.Toplevel(self)
        dlg.title("Gamma Correction")
        dlg.configure(bg=CARD)
        dlg.resizable(False, False)
        tk.Label(dlg, text="Gamma  γ", font=FONT_H2,
                 fg=ACCENT3, bg=CARD, padx=20, pady=10).pack()
        tk.Label(dlg, text="γ < 1 = darker   |   γ = 1 = no change   |   γ > 1 = brighter",
                 font=FONT_TINY, fg=TEXT_DIM, bg=CARD).pack(padx=20)
        gv = tk.DoubleVar(value=1.0)
        ttk.Scale(dlg, from_=0.1, to=4.0, variable=gv,
                  orient="horizontal", length=220).pack(padx=20, pady=(8, 2))
        tk.Label(dlg, textvariable=gv, font=FONT_MONO, fg=ACCENT1, bg=CARD).pack()
        def apply():
            self._push_undo()
            g      = gv.get()
            result = cv2.LUT(img, build_gamma_lut(g))
            self._refresh_output(result)
            direction = "darker" if g < 1 else ("no change" if g == 1 else "brighter")
            self._log(f"Gamma γ={g:.2f} ({direction}).", "success")
            dlg.destroy()
        tk.Button(dlg, text="Apply", command=apply,
                  bg=ACCENT3, fg="white", font=FONT_BODY,
                  padx=20, pady=6, relief="flat", cursor="hand2").pack(pady=10)

    def clahe(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        t0 = time.perf_counter()
        result = clahe_enhance(img, clip_limit=3.0)
        dt = (time.perf_counter()-t0)*1000
        self.stat_time.set(f"{dt:.1f} ms")
        self._refresh_output(result)
        self._log("CLAHE (LAB L-channel, clipLimit=3.0).", "success")

    def unsharp(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(lambda i: unsharp_mask(i, sigma=1.0, strength=1.5), img)
        self._refresh_output(result)
        self._log(f"Unsharp Mask σ=1.0 strength=1.5 ({dt:.1f} ms).", "success")

    def hdr(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(hdr_effect, img)
        self._refresh_output(result)
        self._log(f"HDR Detail Enhance ({dt:.1f} ms).", "success")

    def gaussian_blur(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(lambda i: cv2.GaussianBlur(i, (15, 15), 0), img)
        self._refresh_output(result)
        self._log(f"Gaussian Blur 15×15 ({dt:.1f} ms).", "success")

    def median_blur(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(lambda i: cv2.medianBlur(i, 9), img)
        self._refresh_output(result)
        self._log(f"Median Blur k=9 ({dt:.1f} ms).", "success")

    def bilateral(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(lambda i: cv2.bilateralFilter(i, 9, 75, 75), img)
        self._refresh_output(result)
        self._log(f"Bilateral Filter d=9 σ=75 ({dt:.1f} ms).", "success")

    def box_blur(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(lambda i: cv2.blur(i, (11, 11)), img)
        self._refresh_output(result)
        self._log(f"Box Blur 11×11 ({dt:.1f} ms).", "success")

    def sobel(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        t0 = time.perf_counter()
        result, stats = sobel_magnitude(img)
        dt = (time.perf_counter()-t0)*1000
        self.stat_time.set(f"{dt:.1f} ms")
        self._refresh_output(result)
        self._log(f"Sobel magnitude ({dt:.1f} ms).", "success")
        self._log(f"  Edge px (>{stats['thresh']}): Gx={stats['gx_px']:,}  "
                  f"Gy={stats['gy_px']:,}  Mag={stats['mag_px']:,}", "info")

    def canny(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        t0 = time.perf_counter()
        edges, lo, hi = canny_auto(img)
        dt = (time.perf_counter()-t0)*1000
        self.stat_time.set(f"{dt:.1f} ms")
        result = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        self._refresh_output(result)
        edge_pct = (np.count_nonzero(edges) / edges.size) * 100
        self._log(f"Canny Auto — thresholds: {lo}/{hi} ({dt:.1f} ms).", "success")
        self._log(f"  Edge pixels: {np.count_nonzero(edges):,} ({edge_pct:.2f}%).", "info")

    def sharpen(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype="float32")
        result, dt = self._timed(lambda i: cv2.filter2D(i, -1, kernel), img)
        self._refresh_output(result)
        self._log(f"Laplacian Sharpen ({dt:.1f} ms).", "success")

    def zoom(self, method):
        if self.orig_img is None:
            messagebox.showwarning("No Image", "Please upload an image first.")
            return
        self._push_undo()
        self._zoom_scale += 0.5
        if self._zoom_scale > 4.0:
            self._zoom_scale = 1.5
        interp_map = {
            "nearest":  cv2.INTER_NEAREST,
            "bilinear": cv2.INTER_LINEAR,
            "bicubic":  cv2.INTER_CUBIC,
            "lanczos":  cv2.INTER_LANCZOS4,
        }
        interp = interp_map[method]
        t0 = time.perf_counter()
        zoomed, q = zoom_with_psnr(self.orig_img, self._zoom_scale, interp)
        dt = (time.perf_counter()-t0)*1000
        self.stat_time.set(f"{dt:.1f} ms")
        q_str = f"{q:.1f}" if q != float("inf") else "∞"
        self.stat_psnr.set(f"{q_str} dB")
        self.proc_img = zoomed
        self.out_panel.show_image_zoomed(zoomed)
        self.out_panel.show_histogram(zoomed)
        self._update_stats(zoomed)
        quality = "Excellent" if q > 35 else "Good" if q > 30 else "Fair"
        self._log(f"Zoom ×{self._zoom_scale:.1f} {method} ({dt:.1f} ms)  "
                  f"PSNR: {q_str} dB ({quality}).", "success")

    def rotate90(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        self._refresh_output(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
        self._log("Rotated 90° CW.", "success")

    def rotate_dlg(self):
        img = self._need_img()
        if img is None:
            return
        dlg = tk.Toplevel(self)
        dlg.title("Rotate — Custom Angle")
        dlg.configure(bg=CARD)
        dlg.resizable(False, False)
        tk.Label(dlg, text="Rotation Angle (°)", font=FONT_H2,
                 fg=ACCENT3, bg=CARD, padx=20, pady=10).pack()
        tk.Label(dlg, text="Full-canvas mode — canvas expands to fit",
                 font=FONT_TINY, fg=TEXT_DIM, bg=CARD).pack(padx=20)
        av = tk.DoubleVar(value=0.0)
        ttk.Scale(dlg, from_=-180, to=180, variable=av,
                  orient="horizontal", length=260).pack(padx=20, pady=(8, 2))
        tk.Label(dlg, textvariable=av, font=FONT_MONO, fg=ACCENT1, bg=CARD).pack()
        def apply():
            angle = av.get()
            self._push_undo()
            t0     = time.perf_counter()
            result = rotate_full_canvas(img, angle)
            dt     = (time.perf_counter()-t0)*1000
            self.stat_time.set(f"{dt:.1f} ms")
            self._refresh_output(result)
            h, w = result.shape[:2]
            self._log(f"Rotated {angle:.1f}° full-canvas ({dt:.1f} ms) — "
                      f"new size: {w}×{h}.", "success")
            dlg.destroy()
        tk.Button(dlg, text="Apply", command=apply,
                  bg=ACCENT3, fg="white", font=FONT_BODY,
                  padx=20, pady=6, relief="flat", cursor="hand2").pack(pady=10)

    def flip_h(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        self._refresh_output(cv2.flip(img, 1))
        self._log("Flipped horizontal.", "success")

    def flip_v(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        self._refresh_output(cv2.flip(img, 0))
        self._log("Flipped vertical.", "success")

    def crop_center(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        h, w = img.shape[:2]
        y1, y2 = h//4, 3*h//4
        x1, x2 = w//4, 3*w//4
        self._refresh_output(img[y1:y2, x1:x2])
        self._log(f"Center crop 50% → {x2-x1}×{y2-y1} px.", "success")

    def resize_dlg(self):
        img = self._need_img()
        if img is None:
            return
        dlg = tk.Toplevel(self)
        dlg.title("Resize Image")
        dlg.configure(bg=CARD)
        dlg.resizable(False, False)
        h, w = img.shape[:2]
        tk.Label(dlg, text="Resize Image", font=FONT_H2,
                 fg=ACCENT3, bg=CARD, padx=20, pady=10).pack()
        tk.Label(dlg, text=f"Current: {w} × {h}",
                 font=FONT_TINY, fg=TEXT_DIM, bg=CARD).pack()
        row = tk.Frame(dlg, bg=CARD)
        row.pack(pady=8, padx=20)
        tk.Label(row, text="Width:", font=FONT_BODY, fg=TEXT, bg=CARD).grid(row=0, column=0, padx=4)
        wv = tk.IntVar(value=w)
        tk.Entry(row, textvariable=wv, width=6, bg=PANEL, fg=TEXT,
                 insertbackground=ACCENT1, relief="flat").grid(row=0, column=1, padx=4)
        tk.Label(row, text="Height:", font=FONT_BODY, fg=TEXT, bg=CARD).grid(row=0, column=2, padx=4)
        hv = tk.IntVar(value=h)
        tk.Entry(row, textvariable=hv, width=6, bg=PANEL, fg=TEXT,
                 insertbackground=ACCENT1, relief="flat").grid(row=0, column=3, padx=4)
        def apply():
            try:
                nw, nh = wv.get(), hv.get()
                if nw < 1 or nh < 1:
                    raise ValueError
            except (tk.TclError, ValueError):
                messagebox.showerror("Invalid", "Enter positive integers.")
                return
            self._push_undo()
            result = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
            self._refresh_output(result)
            self._log(f"Resized → {nw}×{nh} px (Lanczos4).", "success")
            dlg.destroy()
        tk.Button(dlg, text="Apply", command=apply,
                  bg=ACCENT3, fg="white", font=FONT_BODY,
                  padx=20, pady=6, relief="flat", cursor="hand2").pack(pady=10)

    def perspective_warp(self):
        img = self._need_img()
        if img is None:
            return
        h, w = img.shape[:2]
        self._push_undo()
        margin = int(min(w, h) * 0.1)
        src = np.float32([[margin, 0], [w-margin, 0],
                          [w, h], [0, h]])
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        M   = cv2.getPerspectiveTransform(src, dst)
        result = cv2.warpPerspective(img, M, (w, h))
        self._refresh_output(result)
        self._log("Perspective warp (keystone correction demo).", "success")

    def to_gray(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self._refresh_output(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        self._log("Converted to Grayscale.", "success")

    def invert(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        self._refresh_output(cv2.bitwise_not(img))
        self._log("Inverted colours.", "success")

    def sepia(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        result = np.clip(cv2.transform(img, kernel), 0, 255).astype("uint8")
        self._refresh_output(result)
        self._log("Sepia tone (Fairchild matrix).", "success")

    def emboss(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        kernel = np.array([[-2,-1,0],[-1,1,1],[0,1,2]], dtype="float32")
        result = np.clip(
            cv2.filter2D(img, -1, kernel).astype("float32") + 128,
            0, 255).astype("uint8")
        self._refresh_output(result)
        self._log("Emboss (diagonal kernel + 128 bias).", "success")

    def thermal(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(thermal_map, img)
        self._refresh_output(result)
        self._log(f"Thermal Map (JET colormap) ({dt:.1f} ms).", "success")

    def night_vis(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(night_vision, img)
        self._refresh_output(result)
        self._log(f"Night Vision (CLAHE + green channel) ({dt:.1f} ms).", "success")

    def water(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(watercolor, img)
        self._refresh_output(result)
        self._log(f"Watercolor stylization ({dt:.1f} ms).", "success")

    def sketch(self, mode):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        t0 = time.perf_counter()
        gray_sk, color_sk = pencil_sketch(img)
        dt = (time.perf_counter()-t0)*1000
        self.stat_time.set(f"{dt:.1f} ms")
        result = gray_sk if mode == "gray" else color_sk
        self._refresh_output(result)
        self._log(f"Pencil Sketch ({mode}) ({dt:.1f} ms).", "success")

    def cartoon(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(cartoonify, img)
        self._refresh_output(result)
        self._log(f"Cartoon Effect ({dt:.1f} ms).", "success")

    def glitch(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(glitch_effect, img)
        self._refresh_output(result)
        self._log(f"Glitch Effect ({dt:.1f} ms).", "success")

    def pixelate_dlg(self):
        img = self._need_img()
        if img is None:
            return
        dlg = tk.Toplevel(self)
        dlg.title("Pixelate")
        dlg.configure(bg=CARD)
        dlg.resizable(False, False)
        tk.Label(dlg, text="Pixel Block Size", font=FONT_H2,
                 fg=ACCENT3, bg=CARD, padx=20, pady=10).pack()
        bv = tk.IntVar(value=10)
        ttk.Scale(dlg, from_=2, to=50, variable=bv,
                  orient="horizontal", length=220).pack(padx=20, pady=(8, 2))
        tk.Label(dlg, textvariable=bv, font=FONT_MONO, fg=ACCENT1, bg=CARD).pack()
        def apply():
            self._push_undo()
            result = pixelate(img, block=bv.get())
            self._refresh_output(result)
            self._log(f"Pixelate block={bv.get()}.", "success")
            dlg.destroy()
        tk.Button(dlg, text="Apply", command=apply,
                  bg=ACCENT3, fg="white", font=FONT_BODY,
                  padx=20, pady=6, relief="flat", cursor="hand2").pack(pady=10)

    def vignette_dlg(self):
        img = self._need_img()
        if img is None:
            return
        dlg = tk.Toplevel(self)
        dlg.title("Vignette")
        dlg.configure(bg=CARD)
        dlg.resizable(False, False)
        tk.Label(dlg, text="Vignette Strength", font=FONT_H2,
                 fg=ACCENT3, bg=CARD, padx=20, pady=10).pack()
        sv = tk.DoubleVar(value=0.5)
        ttk.Scale(dlg, from_=0.1, to=1.0, variable=sv,
                  orient="horizontal", length=220).pack(padx=20, pady=(8, 2))
        tk.Label(dlg, textvariable=sv, font=FONT_MONO, fg=ACCENT1, bg=CARD).pack()
        def apply():
            self._push_undo()
            result = vignette(img, strength=sv.get())
            self._refresh_output(result)
            self._log(f"Vignette strength={sv.get():.2f}.", "success")
            dlg.destroy()
        tk.Button(dlg, text="Apply", command=apply,
                  bg=ACCENT3, fg="white", font=FONT_BODY,
                  padx=20, pady=6, relief="flat", cursor="hand2").pack(pady=10)

    def pencil_lines_fn(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(pencil_lines, img)
        self._refresh_output(result)
        self._log(f"Pencil Lines (divide blend) ({dt:.1f} ms).", "success")

    def add_noise(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        density = 0.02
        result  = add_salt_pepper_noise(img, density=density)
        self._refresh_output(result)
        n = int(img.shape[0] * img.shape[1] * density * 2)
        self._log(f"Salt & Pepper noise (density={density*100:.0f}%  ~{n:,} px).", "warn")

    def add_gauss_noise(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(lambda i: add_gaussian_noise(i, sigma=25), img)
        self._refresh_output(result)
        self._log(f"Gaussian Noise σ=25 ({dt:.1f} ms).", "warn")

    def add_speckle(self):
        img = self._need_img()
        if img is None:
            return
        self._push_undo()
        result, dt = self._timed(lambda i: add_speckle_noise(i, 0.1), img)
        self._refresh_output(result)
        self._log(f"Speckle Noise amount=0.1 ({dt:.1f} ms).", "warn")

    def _noise_info(self):
        messagebox.showinfo(
            "Noise Testing Guide",
            "Three noise types for filter testing:\n\n"
            "Salt & Pepper — random black/white pixels.\n"
            "  Best filter: Median Blur\n\n"
            "Gaussian — additive normal distribution noise.\n"
            "  Best filter: Gaussian Blur / Bilateral\n\n"
            "Speckle — multiplicative noise.\n"
            "  Best filter: Bilateral Filter")

    def _cv_detect(self, img):
        task       = self.cv_task.get()
        detections = 0
        avg_size   = 0.0
        annotated  = img.copy()

        if task == "Face Detection":
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                             minNeighbors=4, minSize=(30, 30))
            detections = len(faces)
            if detections > 0:
                avg_size = float(np.mean([w*h for _,_,w,h in faces]))
            for (x, y, w, h) in faces:
                cv2.rectangle(annotated, (x,y), (x+w,y+h), (0,255,180), 2)
                cv2.putText(annotated, "Face", (x, y-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,180), 1)

        elif task == "QR / Barcode Reader":
            if PYZBAR_OK:
                decoded    = _pyzbar.decode(img)
                detections = len(decoded)
                for obj in decoded:
                    pts = np.array([obj.polygon], dtype="int32")
                    cv2.polylines(annotated, pts, True, (0,220,255), 2)
                    cv2.putText(annotated, obj.data.decode("utf-8"),
                                (obj.rect.left, obj.rect.top-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,220,255), 1)
            else:
                data, pts, _ = _cv_qr.detectAndDecode(img)
                if data and pts is not None:
                    detections = 1
                    pts_int = pts.astype(int).reshape(-1, 1, 2)
                    cv2.polylines(annotated, [pts_int], True, (0,220,255), 2)
                    x, y = pts_int[0][0]
                    cv2.putText(annotated, data, (int(x), int(y)-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,220,255), 1)
                else:
                    detections = 0
                    self._log("No QR code found (OpenCV fallback).", "warn")

        elif task == "Object Contours":
            gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
            blur  = cv2.GaussianBlur(gray, (5,5), 0)
            edges = cv2.Canny(blur, 50, 150)
            cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            large = [c for c in cnts if cv2.contourArea(c) > 500]
            detections = len(large)
            if detections > 0:
                avg_size = float(np.mean([cv2.contourArea(c) for c in large]))
            cv2.drawContours(annotated, large, -1, (0,200,255), 2)

        elif task == "Text (OCR Detect)":
            gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
            blur  = cv2.GaussianBlur(gray, (5,5), 0)
            _, bw = cv2.threshold(blur, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (25,5))
            dilated = cv2.dilate(bw, kernel, iterations=3)
            cnts, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            regions = [c for c in cnts if 200 < cv2.contourArea(c) < 1e6]
            detections = len(regions)
            if detections > 0:
                avg_size = float(np.mean([cv2.contourArea(c) for c in regions]))
            for c in regions:
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(annotated, (x,y), (x+w,y+h), (255,200,0), 2)

        conf = confidence_for_task(task, detections, avg_size)
        return annotated, detections, conf, avg_size

    def _fill_cv_row(self, col, det, conf, avg, dt):
        fg = ACCENT1 if col == 0 else SUCCESS
        avg_str = f"{avg:.0f} px²" if avg > 0 else "—"
        self.cv_rows["Detections"][col].config(text=str(det),       fg=fg)
        self.cv_rows["Confidence"][col].config(text=f"{conf:.0f}%", fg=fg)
        self.cv_rows["Avg Size"][col].config(  text=avg_str,        fg=fg)
        self.cv_rows["Speed (ms)"][col].config( text=f"{dt:.1f}",   fg=fg)

    def run_cv_original(self):
        if self.orig_img is None:
            messagebox.showwarning("No Image", "Upload an image first.")
            return
        self._log(f"Running {self.cv_task.get()} on ORIGINAL…", "info")
        t0 = time.perf_counter()
        ann, det, conf, avg = self._cv_detect(self.orig_img)
        dt = (time.perf_counter()-t0)*1000
        self.in_panel.show_image(ann)
        self._fill_cv_row(0, det, conf, avg, dt)
        self._log(f"Original  → {det} detections  conf={conf:.0f}%  {dt:.1f}ms", "success")
        if self.cv_task.get() == "Face Detection":
            self._log("  (Confidence is proxy — Haar gives no probability.)", "info")

    def run_cv_processed(self):
        img = self._need_img()
        if img is None:
            return
        self._log(f"Running {self.cv_task.get()} on PROCESSED…", "info")
        t0 = time.perf_counter()
        ann, det, conf, avg = self._cv_detect(img)
        dt = (time.perf_counter()-t0)*1000
        self.out_panel.show_image(ann)
        self._fill_cv_row(1, det, conf, avg, dt)
        self._log(f"Processed → {det} detections  conf={conf:.0f}%  {dt:.1f}ms", "success")

    def run_comparison(self):
        if self.orig_img is None or self.proc_img is None:
            messagebox.showwarning("No Image", "Load and process an image first.")
            return
        self.run_cv_original()
        self.run_cv_processed()
        try:
            c_orig = float(self.cv_rows["Confidence"][0].cget("text").strip("%"))
            c_proc = float(self.cv_rows["Confidence"][1].cget("text").strip("%"))
            delta  = c_proc - c_orig
            sign   = "+" if delta >= 0 else ""
            color  = SUCCESS if delta >= 0 else ACCENT2
            self.cv_rows["Score Δ"][0].config(text="—")
            self.cv_rows["Score Δ"][1].config(text=f"{sign}{delta:.0f}%", fg=color)
            label = "improved" if delta > 0 else ("same" if delta == 0 else "degraded")
            self._log(f"Score Δ: {sign}{delta:.0f}%  ({label})",
                      "success" if delta >= 0 else "warn")
        except (ValueError, TypeError):
            pass


if __name__ == "__main__":
    app = VisionEditor()
    app.mainloop()