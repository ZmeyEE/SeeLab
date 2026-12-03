"""Generate synthetic test images that need neither a camera nor any external picture.

    cups.png   gray background with a light gradient, three red cups (hue about 0, 175, 0), one blue and one green cup; tests HSV wrap-around and counting.
    scene.png  many kinds of content in one image: triangle, square, circle, QR code, ArUco marker, text, lines; tests the various detection nodes.
Run: python samples/make_samples.py
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _save(img, path):
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(path)
    return path


def make_cups(path: str = os.path.join(HERE, "cups.png")) -> str:
    rng = np.random.default_rng(0)
    h, w = 480, 640
    grad = np.linspace(120, 190, w, dtype=np.float32)[None, :].repeat(h, 0)     # dark on the left, bright on the right
    img = np.dstack([grad, grad, grad]).astype(np.uint8)
    cups = [  # (center x, y, radius, BGR color)
        (110, 120, 45, (20, 20, 210)),    # red, hue about 0
        (290, 130, 50, (70, 20, 200)),    # purplish red, hue about 175
        (470, 110, 40, (10, 10, 160)),    # dark red
        (160, 340, 55, (200, 90, 20)),    # blue
        (420, 340, 50, (60, 170, 40)),    # green
    ]
    for x, y, r, bgr in cups:
        cv2.circle(img, (x, y), r, bgr, -1, cv2.LINE_AA)
    noise = rng.normal(0, 6, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return _save(img, path)


def make_scene(path: str = os.path.join(HERE, "scene.png")) -> str:
    """White 800x600 background: triangle, square and circle at the upper left; QR (content SEE-123) at the upper right; ArUco id 7, text and lines below."""
    img = np.full((600, 800, 3), 255, np.uint8)
    cv2.fillPoly(img, [np.array([[60, 200], [160, 200], [110, 110]])], (40, 40, 200))       # triangle
    cv2.rectangle(img, (200, 110), (300, 210), (200, 80, 30), -1)                           # square
    cv2.circle(img, (390, 160), 50, (40, 160, 40), -1, cv2.LINE_AA)                         # circle
    qr = cv2.QRCodeEncoder.create().encode("SEE-123")
    qr = cv2.resize(qr, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
    qr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR) if qr.ndim == 2 else qr
    img[40:40 + qr.shape[0], 560:560 + qr.shape[1]] = qr
    ad = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.cvtColor(cv2.aruco.generateImageMarker(ad, 7, 140), cv2.COLOR_GRAY2BGR)
    img[330:470, 80:220] = marker
    cv2.putText(img, "SeeLab", (280, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (30, 30, 30), 3, cv2.LINE_AA)
    cv2.line(img, (280, 500), (760, 460), (0, 0, 0), 3)
    cv2.line(img, (280, 540), (760, 540), (0, 0, 0), 3)
    return _save(img, path)


if __name__ == "__main__":
    print(make_cups())
    print(make_scene())


def make_video(path: str | None = None, frames: int = 150, fps: int = 25) -> str:
    """Synthetic video balls.mp4: four bouncing balls (red, green, blue, yellow) and one block moving sideways on a dark gray background.

    Purpose: used by the video examples in the "Examples" menu (background subtraction, optical flow, color tracking); it needs no external video and has no copyright issue.
    The paths of the balls and the block are fixed mathematical functions (reflecting at the borders), so the content is identical every time and tests can check against known answers.
    """
    path = path or os.path.join(HERE, "balls.mp4")
    w, h = 640, 480
    balls = [  # (start x, y, velocity vx, vy, radius, BGR color)
        (100, 120, 5.5, 3.5, 28, (40, 40, 220)),      # red
        (400, 300, -4.0, 4.5, 24, (60, 200, 60)),     # green
        (250, 400, 3.0, -5.0, 30, (220, 120, 40)),    # blue
        (520, 90, -6.0, -2.5, 20, (40, 220, 230)),    # yellow
    ]
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not wr.isOpened():
        raise RuntimeError("Cannot create the video file (the OpenCV mp4v encoder is not available)")
    pos = [[b[0], b[1], b[2], b[3]] for b in balls]
    for f in range(frames):
        img = np.full((h, w, 3), 55, np.uint8)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (90, 90, 90), 3)
        for p, b in zip(pos, balls):
            r = b[4]
            p[0] += p[2]; p[1] += p[3]
            if p[0] < r or p[0] > w - r:
                p[2] = -p[2]; p[0] = max(r, min(w - r, p[0]))
            if p[1] < r or p[1] > h - r:
                p[3] = -p[3]; p[1] = max(r, min(h - r, p[1]))
            cv2.circle(img, (int(p[0]), int(p[1])), r, b[5], -1, cv2.LINE_AA)
        x = int((f * 6) % (w + 120)) - 60                      # the block crosses the picture horizontally
        cv2.rectangle(img, (x, 200), (x + 60, 250), (200, 200, 200), -1)
        wr.write(img)
    wr.release()
    return path
