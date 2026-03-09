from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass


def _print_install_help() -> None:
    msg = r"""
`mediapipe` modülü bulunamadı.

Öneri:
  conda create -n signcam311 python=3.11 -y
  conda activate signcam311
  pip install --upgrade pip
  pip install mediapipe opencv-python tensorflow pandas numpy

Sonra:
  python kamera.py
"""
    print(msg.strip())


def _try_import_runtime_deps():
    try:
        import cv2  # noqa: F401
    except Exception as e:
        raise RuntimeError("OpenCV gerekli: pip install opencv-python") from e

    try:
        import tensorflow as tf  # noqa: F401
    except Exception as e:
        raise RuntimeError(f"TensorFlow import hatası: {e}") from e

    try:
        import mediapipe as mp  # noqa: F401
        from mediapipe.tasks import python  # noqa: F401
        from mediapipe.tasks.python import vision  # noqa: F401
    except ModuleNotFoundError:
        _print_install_help()
        raise SystemExit(2)
    except Exception as e:
        raise RuntimeError(f"MediaPipe import hatası: {e}") from e

    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    import tensorflow as tf

    return cv2, mp, python, vision, tf


@dataclass
class MPModels:
    hand: object
    pose: object
    face: object


def initialize_mediapipe_models(base_dir: str, mp, python, vision) -> MPModels:
    """
    Eğitimle aynı: pose_landmarker_lite.task
    Beklenen dosyalar:
      {base_dir}/mediapipe_models/
        - hand_landmarker.task
        - pose_landmarker_lite.task
        - face_landmarker.task
    """
    model_dir = os.path.join(base_dir, "mediapipe_models")
    hand_path = os.path.join(model_dir, "hand_landmarker.task")
    pose_path = os.path.join(model_dir, "pose_landmarker_lite.task")
    face_path = os.path.join(model_dir, "face_landmarker.task")

    missing = [p for p in (hand_path, pose_path, face_path) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "MediaPipe model dosyaları bulunamadı. Eksikler:\n- " + "\n- ".join(missing)
        )

    base = lambda p: python.BaseOptions(model_asset_path=p)

    hand = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=base(hand_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
        )
    )

    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=base(pose_path),
            running_mode=vision.RunningMode.IMAGE,
        )
    )

    face = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=base(face_path),
            running_mode=vision.RunningMode.IMAGE,
        )
    )

    return MPModels(hand=hand, pose=pose, face=face)


class _Res:
    pass


def mediapipe_detection(frame_bgr, models: MPModels, cv2, mp):
    image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    res = _Res()
    res.pose_landmarks = models.pose.detect(mp_image).pose_landmarks
    res.face_landmarks = models.face.detect(mp_image).face_landmarks

    hand_out = models.hand.detect(mp_image)
    res.left_hand = None
    res.right_hand = None
    if hand_out.hand_landmarks:
        for i, h in enumerate(hand_out.hand_landmarks):
            if hand_out.handedness[i][0].category_name == "Left":
                res.left_hand = h
            else:
                res.right_hand = h

    return res


def extract_keypoints(results):
    """
    Eğitimdeki extract_keypoints ile aynı mantık.
    33 pose*(x,y,z,vis) + 468 face*(x,y,z) + 21 lh*(x,y,z) + 21 rh*(x,y,z) = 1662
    """
    import numpy as np

    def get_v(lms, count, vis=False):
        if not lms:
            return np.zeros(count * (4 if vis else 3), dtype=np.float32)

        # Task API bazen "list of persons" döndürebilir -> ilk kişiyi al
        actual_lms = lms[0] if isinstance(lms, list) and len(lms) > 0 and not hasattr(lms[0], "x") else lms

        data = []
        for i in range(count):
            if i < len(actual_lms):
                m = actual_lms[i]
                data.extend([m.x, m.y, m.z])
                if vis:
                    data.append(getattr(m, "visibility", 0.0))
            else:
                data.extend([0.0] * (4 if vis else 3))
        return np.array(data, dtype=np.float32)

    pose_data = get_v(results.pose_landmarks, 33, vis=True)
    face_data = get_v(results.face_landmarks, 468, vis=False)
    lh_data = get_v(results.left_hand, 21, vis=False)
    rh_data = get_v(results.right_hand, 21, vis=False)

    combined = np.concatenate([pose_data, face_data, lh_data, rh_data])
    if combined.shape[0] != 1662:
        fixed = np.zeros(1662, dtype=np.float32)
        n = min(1662, combined.shape[0])
        fixed[:n] = combined[:n]
        return fixed
    return combined


def load_first10_labels(base_dir: str):
    import pandas as pd
    path = os.path.join(base_dir, "SignList_ClassId_TR_EN.csv")
    df = pd.read_csv(path).sort_values("ClassId").reset_index(drop=True)
    df10 = df[df["ClassId"] < 10].copy()
    tr = df10["TR"].tolist()
    en = df10["EN"].tolist()
    return tr, en


def draw_prob_bars(img, probs, labels, cv2, top_left=(10, 70)):
    x0, y0 = top_left
    bar_w = 240
    bar_h = 18
    gap = 6

    for i, (p, name) in enumerate(zip(probs.tolist(), labels)):
        y = y0 + i * (bar_h + gap)
        cv2.rectangle(img, (x0, y), (x0 + bar_w, y + bar_h), (40, 40, 40), thickness=-1)
        fill = int(bar_w * max(0.0, min(1.0, float(p))))
        cv2.rectangle(img, (x0, y), (x0 + fill, y + bar_h), (60, 200, 100), thickness=-1)
        txt = f"{i}:{name}  {p*100:5.1f}%"
        cv2.putText(
            img,
            txt,
            (x0 + bar_w + 10, y + bar_h - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (230, 230, 230),
            1,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--model", default="sign_language_model_final.h5")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--ema", type=float, default=0.0, help="0=no smoothing, 0.7 iyi")
    parser.add_argument("--show-en", action="store_true")
    parser.add_argument("--fps", type=float, default=0.0)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--buffer-len", type=int, default=90, help="linspace için canlı buffer uzunluğu")
    args = parser.parse_args()

    cv2, mp, python, vision, tf = _try_import_runtime_deps()
    import numpy as np

    base_dir = args.base_dir
    model_path = args.model
    if not os.path.isabs(model_path):
        model_path = os.path.join(base_dir, model_path)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model bulunamadı: {model_path}")

    tr, en = load_first10_labels(base_dir)
    labels = en if args.show_en else tr

    print("Loading model:", model_path)
    model = tf.keras.models.load_model(model_path, compile=False)
    print("Model input:", model.input_shape, "output:", model.output_shape)

    print("Initializing MediaPipe models...")
    mp_models = initialize_mediapipe_models(base_dir, mp, python, vision)
    print("Ready. Starting camera.")

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera açılamadı. --camera-index {args.camera_index} deneyin.")

    seq_len = int(args.sequence_length)
    buffer_len = int(args.buffer_len)

    seq = []
    smoothed = np.zeros(10, dtype=np.float32)
    ema = float(args.ema)

    last_throttle_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if args.mirror:
            frame = cv2.flip(frame, 1)

        res = mediapipe_detection(frame, mp_models, cv2, mp)
        keypoints = extract_keypoints(res)

        if args.debug:
            nz = int((keypoints != 0).sum())
            cv2.putText(
                frame,
                f"nonzero={nz}/1662",
                (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
            )

        # --- canlı buffer + eğitim benzeri linspace seçimi ---
        seq.append(keypoints)
        if len(seq) > buffer_len:
            seq = seq[-buffer_len:]

        if len(seq) >= seq_len:
            idx = np.linspace(0, len(seq) - 1, seq_len, dtype=int)
            sampled = [seq[i] for i in idx]

            x = np.expand_dims(np.asarray(sampled, dtype=np.float32), axis=0)  # (1,30,1662)
            probs = model.predict(x, verbose=0)[0].astype(np.float32)  # (10,)

            smoothed = ema * smoothed + (1.0 - ema) * probs if ema > 0.0 else probs

            pred = int(smoothed.argmax())
            conf = float(smoothed[pred])
            probs_sum = float(smoothed.sum())

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 62), (0, 0, 0), thickness=-1)
            cv2.putText(frame, "ESC: cikis", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
            cv2.putText(frame, f"Tahmin: {pred}:{labels[pred]}  guven={conf*100:.1f}%",
                        (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 220, 120), 2)

            if args.debug:
                cv2.putText(frame, f"probs.sum={probs_sum:.3f}", (200, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)

            draw_prob_bars(frame, smoothed, labels, cv2, top_left=(10, 70))

        else:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 55), (0, 0, 0), thickness=-1)
            cv2.putText(frame, f"Sequence doluyor... ({len(seq)}/{seq_len}) ESC: cikis",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 80), 2)

        cv2.imshow("SignCam", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

        if args.fps and args.fps > 0:
            dt = time.time() - last_throttle_time
            target = 1.0 / float(args.fps)
            if dt < target:
                time.sleep(target - dt)
            last_throttle_time = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)