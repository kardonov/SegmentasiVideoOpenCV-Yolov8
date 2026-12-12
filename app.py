"""
Segmentasi Instance Video - OpenCV (cv2.dnn) + Streamlit
Gaya keluaran: mask transparan berwarna per kelas + garis tepi bercahaya (glow).

Model : YOLOv8-seg dalam format ONNX (diekspor sekali dengan export_model.py).
        Seluruh inferensi & pemrosesan citra memakai OpenCV (tanpa PyTorch saat runtime).

Jalankan : python -m streamlit run app.py
"""
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import streamlit as st

# --------------------------------------------------------------------------- #
# Konfigurasi kelas (COCO-80) dan warna (BGR)
# --------------------------------------------------------------------------- #
COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

# person=cyan, car=ungu, motor=merah muda, bus/truck=kuning, sepeda=hijau
CLASS_COLORS = {
    0: (255, 200, 0),
    1: (100, 220, 60),
    2: (255, 110, 160),
    3: (120, 80, 255),
    5: (0, 210, 255),
    7: (0, 210, 255),
}
DEFAULT_COLOR = (0, 140, 255)
DEFAULT_CLASSES = [0, 1, 2, 3, 5, 7]


def color_of(cid):
    return CLASS_COLORS.get(int(cid), DEFAULT_COLOR)


# --------------------------------------------------------------------------- #
# Segmenter: YOLOv8-seg via cv2.dnn
# --------------------------------------------------------------------------- #
class YoloSeg:
    def __init__(self, onnx_path, imgsz=640):
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        self.size = imgsz

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def predict(self, frame, conf=0.35, iou=0.5, allowed=None):
        """Mengembalikan list (mask_bool[H,W], class_id, score, (x1,y1,x2,y2))."""
        S = self.size
        h, w = frame.shape[:2]

        # --- letterbox ---
        r = min(S / h, S / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (S - nw) // 2, (S - nh) // 2
        canvas = np.full((S, S, 3), 114, np.uint8)
        canvas[dh:dh + nh, dw:dw + nw] = cv2.resize(frame, (nw, nh))

        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (S, S), swapRB=True)
        self.net.setInput(blob)
        outs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        pred = next(o for o in outs if o.ndim == 3)[0].T          # (N, 4+nc+32)
        protos = next(o for o in outs if o.ndim == 4)[0]          # (32, mh, mw)
        nm, mh, mw = protos.shape
        nc = pred.shape[1] - 4 - nm

        scores_all = pred[:, 4:4 + nc]
        cls = scores_all.argmax(1)
        scr = scores_all.max(1)
        keep = scr > conf
        if allowed is not None:
            keep &= np.isin(cls, list(allowed))
        if not keep.any():
            return []
        pred, cls, scr = pred[keep], cls[keep], scr[keep]

        # --- NMS (kelas-aware lewat offset) ---
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        xywh = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
        shifted = xywh.copy()
        shifted[:, 0] += cls * (S * 2)
        idx = cv2.dnn.NMSBoxes(shifted.tolist(), scr.tolist(), conf, iou)
        if len(idx) == 0:
            return []
        idx = np.array(idx).flatten()

        coeffs = pred[idx, 4 + nc:]
        masks = self._sigmoid(coeffs @ protos.reshape(nm, -1)).reshape(-1, mh, mw)

        pr = mw / S
        y0, y1 = int(round(dh * pr)), int(round((dh + nh) * pr))
        x0, x1 = int(round(dw * pr)), int(round((dw + nw) * pr))

        results = []
        for k, i in enumerate(idx):
            bx1 = int(np.clip((xywh[i, 0] - dw) / r, 0, w - 1))
            by1 = int(np.clip((xywh[i, 1] - dh) / r, 0, h - 1))
            bx2 = int(np.clip((xywh[i, 0] + xywh[i, 2] - dw) / r, 0, w - 1))
            by2 = int(np.clip((xywh[i, 1] + xywh[i, 3] - dh) / r, 0, h - 1))
            if bx2 <= bx1 or by2 <= by1:
                continue
            m = cv2.resize(masks[k][y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
            full = np.zeros((h, w), bool)
            full[by1:by2, bx1:bx2] = m[by1:by2, bx1:bx2]
            if full.any():
                results.append((full, int(cls[i]), float(scr[i]), (bx1, by1, bx2, by2)))
        return results


# --------------------------------------------------------------------------- #
# Render gaya "glow segmentation"
# --------------------------------------------------------------------------- #
def render(frame, dets, alpha=0.40, glow_sigma=3.0, show_label=False):
    out = frame.copy()
    layer = np.zeros_like(frame)
    union = np.zeros(frame.shape[:2], bool)
    glow = np.zeros_like(frame)

    for mask, cid, sc, box in dets:
        col = np.array(color_of(cid), np.uint8)
        layer[mask] = col
        union |= mask
        light = tuple(int(v) for v in (col.astype(int) * 0.5 + 127))
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(glow, cnts, -1, light, 2, cv2.LINE_AA)

    if union.any():
        out[union] = (frame[union] * (1 - alpha) + layer[union] * alpha).astype(np.uint8)
    out = cv2.add(out, cv2.GaussianBlur(glow, (0, 0), glow_sigma))
    out = cv2.add(out, glow)

    if show_label:
        for mask, cid, sc, (x1, y1, x2, y2) in dets:
            cv2.putText(out, f"{COCO[cid]} {sc:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- #
# Utilitas video
# --------------------------------------------------------------------------- #
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_h264(src, dst):
    """Ubah mp4v -> H.264 agar bisa diputar di browser. Jika gagal, kembalikan src."""
    exe = ffmpeg_exe()
    if not exe:
        return src
    cmd = [exe, "-y", "-i", src, "-vcodec", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "23", "-preset", "veryfast", "-movflags", "+faststart", dst]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return dst
    except Exception:
        return src


@st.cache_resource(show_spinner="Memuat model...")
def load_model(path, imgsz):
    return YoloSeg(path, imgsz)


# --------------------------------------------------------------------------- #
# UI Streamlit
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(page_title="Segmentasi Video OpenCV", page_icon="🎯", layout="wide")
    st.title("🎯 Segmentasi Instance Video — OpenCV + Streamlit")
    st.caption("Unggah video → diproses dengan OpenCV (cv2.dnn, YOLOv8-seg ONNX) → "
               "video hasil segmentasi berwarna dengan outline bercahaya.")

    with st.sidebar:
        st.header("Pengaturan")
        model_path = st.text_input("Path model ONNX", "yolov8n-seg.onnx")
        imgsz = st.selectbox("Ukuran input model", [320, 480, 640], index=2)
        conf = st.slider("Confidence", 0.05, 0.90, 0.35, 0.05)
        iou = st.slider("IoU NMS", 0.10, 0.90, 0.50, 0.05)
        alpha = st.slider("Transparansi mask", 0.10, 0.80, 0.40, 0.05)
        glow = st.slider("Kekuatan glow", 0.0, 8.0, 3.0, 0.5)
        max_w = st.select_slider("Lebar maks. video keluaran (px)", [480, 640, 960, 1280, 1920], value=960)
        classes = st.multiselect(
            "Kelas yang disegmentasi",
            options=list(range(len(COCO))),
            default=DEFAULT_CLASSES,
            format_func=lambda i: COCO[i],
        )
        show_label = st.checkbox("Tampilkan label", value=False)

    if not os.path.exists(model_path):
        st.error(f"Model `{model_path}` tidak ditemukan.")
        st.code("pip install ultralytics onnx\npython export_model.py", language="bash")
        st.stop()

    up = st.file_uploader("Unggah video", type=["mp4", "avi", "mov", "mkv", "webm"])
    if up is None:
        st.info("Silakan unggah video terlebih dahulu.")
        st.stop()

    tmpdir = tempfile.mkdtemp()
    in_path = os.path.join(tmpdir, "input" + os.path.splitext(up.name)[1])
    with open(in_path, "wb") as f:
        f.write(up.read())

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Video asli")
        st.video(in_path)
    with col2:
        st.subheader("Hasil segmentasi")
        slot = st.empty()

    if not st.button("▶️ Mulai segmentasi", type="primary"):
        st.stop()

    model = load_model(model_path, imgsz)
    cap = cv2.VideoCapture(in_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 120:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, max_w / W)
    ow, oh = int(W * s) // 2 * 2, int(H * s) // 2 * 2

    raw_path = os.path.join(tmpdir, "raw.mp4")
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))

    bar = st.progress(0.0, text="Memproses frame...")
    n = 0
    allowed = set(classes) if classes else None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if (ow, oh) != (W, H):
            frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        dets = model.predict(frame, conf, iou, allowed)
        out = render(frame, dets, alpha, glow, show_label)
        writer.write(out)
        n += 1
        if n % 3 == 0:
            slot.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
        bar.progress(min(n / total, 1.0), text=f"Memproses frame {n}/{total}")
    cap.release()
    writer.release()
    bar.empty()

    final = to_h264(raw_path, os.path.join(tmpdir, "hasil_segmentasi.mp4"))
    slot.empty()
    with col2:
        with open(final, "rb") as f:
            data = f.read()
        st.video(data)
        st.download_button("⬇️ Unduh video hasil", data, file_name="hasil_segmentasi.mp4", mime="video/mp4")
    st.success(f"Selesai: {n} frame diproses.")


if __name__ == "__main__":
    if st.runtime.exists():
        main()
    else:
        print("Jalankan aplikasi dengan: streamlit run app.py")
