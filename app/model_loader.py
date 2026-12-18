import base64
import io
import time
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from keras_facenet import FaceNet
from mtcnn import MTCNN
from PIL import Image, ImageFilter, ImageOps
from skimage.util import random_noise


def build_cbam_block(input_feature, ratio=8):
    channel = input_feature.shape[-1]
    shared_layer_one = tf.keras.layers.Dense(
        channel // ratio, activation="relu", kernel_initializer="he_normal"
    )
    shared_layer_two = tf.keras.layers.Dense(
        channel, kernel_initializer="he_normal"
    )

    avg_pool = tf.keras.layers.Reshape((1, 1, channel))(
        tf.keras.layers.GlobalAveragePooling2D()(input_feature)
    )
    avg_pool = shared_layer_two(shared_layer_one(avg_pool))

    max_pool = tf.keras.layers.Reshape((1, 1, channel))(
        tf.keras.layers.GlobalMaxPooling2D()(input_feature)
    )
    max_pool = shared_layer_two(shared_layer_one(max_pool))

    channel_attention = tf.keras.layers.Activation("sigmoid")(
        tf.keras.layers.Add()([avg_pool, max_pool])
    )
    x = tf.keras.layers.multiply([input_feature, channel_attention])

    avg_pool_spatial = keras.layers.Lambda(
        lambda z: keras.ops.mean(z, axis=-1, keepdims=True)
    )(x)
    max_pool_spatial = keras.layers.Lambda(
        lambda z: keras.ops.max(z, axis=-1, keepdims=True)
    )(x)
    concat = tf.keras.layers.Concatenate(axis=-1)(
        [avg_pool_spatial, max_pool_spatial]
    )
    spatial_attention = tf.keras.layers.Conv2D(
        1, kernel_size=7, padding="same", activation="sigmoid"
    )(concat)
    return tf.keras.layers.multiply([x, spatial_attention])


class DualFaceVerifier:
    def __init__(self, weights_dir: Path):
        m1_path = self._resolve_weight(
            weights_dir,
            "model1_facenet_cbam_cosine.weights.h5",
            "Model 1 (FaceNet + CBAM Cosine)",
        )
        m2_path = self._resolve_weight(
            weights_dir,
            "model2_facenet_std_euclidean.weights.h5",
            "Model 2 (FaceNet Standar Euclidean)",
        )

        self.detector = MTCNN()

        # --- BANGUN MODEL 1: FaceNet + CBAM + L2 Norm (Cosine, 128-d) ---
        aug_1 = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.01),
            ],
            name="data_augmentation",
        )
        inputs_1 = tf.keras.Input(shape=(160, 160, 3))
        x1 = aug_1(inputs_1)
        base_fn_1 = FaceNet().model
        cropped_1 = tf.keras.Model(
            inputs=base_fn_1.input,
            outputs=base_fn_1.get_layer("Mixed_7a").output,
        )
        x1 = cropped_1(x1)
        x1 = build_cbam_block(x1, ratio=8)
        x1 = tf.keras.layers.GlobalAveragePooling2D()(x1)
        x1 = tf.keras.layers.Dense(128)(x1)
        x1 = tf.keras.layers.Lambda(
            lambda z: tf.math.l2_normalize(z, axis=1)
        )(x1)
        self.model_1 = tf.keras.Model(inputs=inputs_1, outputs=x1)
        self.model_1.load_weights(str(m1_path))

        # --- BANGUN MODEL 2: FaceNet Standar (Euclidean, 512-d) ---
        aug_2 = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.01),
            ],
            name="data_augmentation",
        )
        inputs_2 = tf.keras.Input(shape=(160, 160, 3))
        x2 = aug_2(inputs_2)
        x2 = FaceNet().model(x2)
        self.model_2 = tf.keras.Model(inputs=inputs_2, outputs=x2)
        self.model_2.load_weights(str(m2_path))

        dummy = np.zeros((1, 160, 160, 3), dtype=np.float32)
        self.model_1(dummy, training=False)
        self.model_2(dummy, training=False)

    @staticmethod
    def _resolve_weight(weights_dir: Path, filename: str, label: str) -> Path:
        search_dirs = [weights_dir, weights_dir.parent]
        for folder in search_dirs:
            p = folder / filename
            if p.exists():
                return p
        raise FileNotFoundError(
            f"File '{filename}' untuk {label} tidak ditemukan di {weights_dir} maupun {weights_dir.parent}."
        )

    def detect_and_crop_face(self, image_bytes: bytes, source_label: str):
        try:
            pil_img = Image.open(io.BytesIO(image_bytes))
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        except Exception:
            raise ValueError(f"File gambar {source_label} tidak dapat dibaca atau rusak.")

        img_rgb = np.array(pil_img, dtype=np.uint8)
        detections = self.detector.detect_faces(img_rgb)

        valid_faces = [d for d in detections if d.get("confidence", 0) >= 0.85]
        if not valid_faces:
            valid_faces = detections

        if not valid_faces:
            raise ValueError(
                f"Wajah tidak terdeteksi pada foto {source_label}. "
                "Pastikan pencahayaan cukup dan wajah menghadap kamera."
            )

        best_face = max(valid_faces, key=lambda d: d["box"][2] * d["box"][3])
        x, y, w, h = best_face["box"]
        x, y = max(0, x), max(0, y)

        # Margin diperkecil ke 5% agar fokus ke area inti wajah & membuang latar dokumen
        img_h, img_w = img_rgb.shape[:2]
        pad_w = int(w * 0.05)
        pad_h = int(h * 0.05)
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(img_w, x + w + pad_w)
        y2 = min(img_h, y + h + pad_h)

        face_crop = pil_img.crop((x1, y1, x2, y2))
        face_resized = face_crop.resize((160, 160), Image.Resampling.BILINEAR)
        face_float = np.asarray(face_resized, dtype=np.float32) / 255.0

        bbox_info = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
        return face_float, bbox_info

    def apply_degradation(self, img_float: np.ndarray, mode: str):
        if mode == "blur":
            uint8_img = np.clip(img_float * 255.0, 0, 255).astype(np.uint8)
            blurred_pil = Image.fromarray(uint8_img).filter(ImageFilter.GaussianBlur(radius=2.0))
            degraded = np.asarray(blurred_pil, dtype=np.float32) / 255.0
            label = "Gaussian Blur (11x11)"
        elif mode == "sp_003":
            degraded = random_noise(img_float, mode="s&p", amount=0.03).astype(np.float32)
            label = "Salt & Pepper (0.03)"
        elif mode == "sp_005":
            degraded = random_noise(img_float, mode="s&p", amount=0.05).astype(np.float32)
            label = "Salt & Pepper (0.05)"
        else:
            degraded = img_float
            label = "Normal (Tanpa Degradasi Sintetis)"
        return degraded, label

    @staticmethod
    def to_base64_jpeg(img_float_rgb: np.ndarray) -> str:
        img_uint8_rgb = np.clip(img_float_rgb * 255.0, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(img_uint8_rgb).save(buf, format="JPEG", quality=92)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

    def verify(
        self,
        ktp_bytes: bytes,
        selfie_bytes: bytes,
        degradation_mode: str = "normal",
        threshold_m1: float = 0.64,
        threshold_m2: float = 1.0,
    ) -> dict:
        ktp_face, ktp_bbox = self.detect_and_crop_face(ktp_bytes, "Dokumen")
        selfie_face, selfie_bbox = self.detect_and_crop_face(selfie_bytes, "Selfie")

        ktp_processed, degradation_label = self.apply_degradation(ktp_face, degradation_mode)

        tensor_ktp = np.expand_dims(ktp_processed, axis=0)
        tensor_selfie = np.expand_dims(selfie_face, axis=0)

        # --- INFERENSI MODEL 1: FaceNet + CBAM (Cosine) ---
        t0_m1 = time.perf_counter()
        emb1_ktp = self.model_1(tensor_ktp, training=False).numpy()
        emb1_selfie = self.model_1(tensor_selfie, training=False).numpy()
        dist_m1 = float(1.0 - np.sum(emb1_ktp * emb1_selfie))
        time_m1_ms = (time.perf_counter() - t0_m1) * 1000.0

        valid_m1 = bool(dist_m1 < threshold_m1)
        margin_m1 = float(threshold_m1 - dist_m1)
        sim_m1 = float(np.clip((1.0 - dist_m1) * 100.0, 0.0, 100.0))

        # --- INFERENSI MODEL 2: FaceNet Standar (Euclidean) ---
        t0_m2 = time.perf_counter()
        emb2_ktp = self.model_2(tensor_ktp, training=False).numpy()
        emb2_selfie = self.model_2(tensor_selfie, training=False).numpy()
        dist_m2 = float(np.linalg.norm(emb2_ktp - emb2_selfie))
        time_m2_ms = (time.perf_counter() - t0_m2) * 1000.0

        valid_m2 = bool(dist_m2 < threshold_m2)
        margin_m2 = float(threshold_m2 - dist_m2)
        sim_m2 = float(np.clip((1.0 - (dist_m2 / 2.0)) * 100.0, 0.0, 100.0))

        return {
            "degradation_applied": degradation_label,
            "preprocessing": {
                "input_size": "160x160x3",
                "ktp_bbox": ktp_bbox,
                "selfie_bbox": selfie_bbox,
                "ktp_crop_base64": self.to_base64_jpeg(ktp_processed),
                "selfie_crop_base64": self.to_base64_jpeg(selfie_face),
            },
            "model_1": {
                "name": "Model 1 — FaceNet + CBAM (Cosine)",
                "role": "Model Usulan (Acc LFW: 91.37%)",
                "embedding_dim": 128,
                "metric": "Cosine Distance",
                "distance": round(dist_m1, 4),
                "threshold": round(threshold_m1, 4),
                "margin_to_threshold": round(margin_m1, 4),
                "similarity_percent": round(sim_m1, 2),
                "is_valid": valid_m1,
                "status_label": "VALID (COCOK)" if valid_m1 else "TIDAK VALID (BERBEDA)",
                "inference_time_ms": round(time_m1_ms, 2),
            },
            "model_2": {
                "name": "Model 2 — FaceNet Standar (Euclidean)",
                "role": "Model Baseline (Acc LFW: 90.77%)",
                "embedding_dim": 512,
                "metric": "Euclidean Distance",
                "distance": round(dist_m2, 4),
                "threshold": round(threshold_m2, 4),
                "margin_to_threshold": round(margin_m2, 4),
                "similarity_percent": round(sim_m2, 2),
                "is_valid": valid_m2,
                "status_label": "VALID (COCOK)" if valid_m2 else "TIDAK VALID (BERBEDA)",
                "inference_time_ms": round(time_m2_ms, 2),
            },
        }