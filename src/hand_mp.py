"""3편 MediaPipe 손 판별: 손의 점 21개 위치로 펴진 손가락을 세어 rock / scissors / paper를 정한다.

준비(한 번만):
    python -m pip install opencv-contrib-python==5.1.0.95 mediapipe==1.2.3
    python src/get_models.py hand
검사:
    python src/hand_mp.py --test      # 웹캠 없이 자체 검사

이미 학습된 모델(Hand Landmarker)을 받아서 돌리기만 한다. MediaPipe Tasks API를 쓴다.
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL = Path("models/hand_landmarker.task")
WRIST = 0
# 손가락별 (뿌리 MCP, 가운데 마디 PIP, 끝 TIP) 점 번호. 공식 문서의 21개 점 번호를 따른다
FINGERS = {"index": (5, 6, 8), "middle": (9, 10, 12), "ring": (13, 14, 16), "pinky": (17, 18, 20)}
# 손목에서 손끝이 가운데 마디보다 이만큼 더 멀면 편 손가락(경험값). 손 방향과 상관없이 쓸 수 있다
EXTEND_RATIO = 1.1


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def extended_fingers(points):
    """검지·중지·약지·새끼 순서로 폈는지(True/False). 엄지는 판정에 쓰지 않는다"""
    w = points[WRIST]
    return [dist(w, points[tip]) > dist(w, points[pip]) * EXTEND_RATIO for _, pip, tip in FINGERS.values()]


def classify_points(points):
    """점 21개(픽셀 좌표) → rock / scissors / paper, 애매하면 None"""
    index, middle, ring, pinky = extended_fingers(points)
    n = index + middle + ring + pinky
    if n == 0:
        return "rock"
    if index and middle and not ring and not pinky:
        return "scissors"
    if n >= 3:
        return "paper"
    return None


class Detector:
    """웹캠 화면에서 손 하나의 점 21개를 찾는다(VIDEO 모드: 시간 순서대로 넣어야 함)"""

    def __init__(self, model=MODEL):
        if not Path(model).exists():
            raise SystemExit(f"모델 파일이 없어요: {model}\n먼저 실행: python src/get_models.py hand")
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.last_ms = -1

    def detect(self, bgr, timestamp_ms):
        """손이 있으면 점 21개 [(x, y) 픽셀], 없으면 None"""
        timestamp_ms = max(int(timestamp_ms), self.last_ms + 1)   # 시간은 계속 커져야 한다
        self.last_ms = timestamp_ms
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)                 # OpenCV는 BGR, MediaPipe는 RGB
        result = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        if not result.hand_landmarks:
            return None
        h, w = bgr.shape[:2]
        return [(lm.x * w, lm.y * h) for lm in result.hand_landmarks[0]]

    def close(self):
        self.landmarker.close()


# ---- 웹캠 없이 하는 자체 검사 ----
def fake_hand(up):
    """손가락 4개(검지~새끼)를 폈는지에 따라 점 21개를 만든다(손바닥이 위를 향한 손)"""
    pts = [(0.0, 0.0)] * 21
    pts[WRIST] = (200.0, 400.0)
    for i in range(1, 5):                      # 엄지
        pts[i] = (200.0 - 25 * i, 380.0 - 15 * i)
    for k, (mcp, pip, tip) in enumerate(FINGERS.values()):
        x = 140.0 + 40 * k
        pts[mcp], pts[pip] = (x, 290.0), (x, 240.0)
        pts[mcp + 2] = (x, 200.0) if up[k] else (x, 270.0)
        pts[tip] = (x, 160.0) if up[k] else (x, 300.0)       # 접으면 손끝이 손바닥 쪽으로
    return pts


def self_test():
    checks = 0

    def check(cond, msg):
        nonlocal checks
        if not cond:
            raise AssertionError(msg)
        checks += 1

    cases = {(0, 0, 0, 0): "rock", (1, 1, 0, 0): "scissors", (1, 1, 1, 1): "paper",
             (0, 1, 1, 1): "paper", (1, 0, 0, 0): None, (1, 0, 0, 1): None}
    for up, want in cases.items():
        check(classify_points(fake_hand(up)) == want, f"{up} → {want}")

    # 손을 돌려도(옆으로 눕혀도) 같은 판정
    for up, want in cases.items():
        rotated = [(400 - y, x) for x, y in fake_hand(up)]
        check(classify_points(rotated) == want, f"돌린 손 {up} → {want}")

    # 모델이 있으면: 불러오기, 손 없는 화면 → None, 시간이 뒤로 가도 오류 없음
    if MODEL.exists():
        d = Detector()
        blank = np.full((480, 640, 3), (200, 120, 60), np.uint8)
        check(d.detect(blank, 0) is None, "손 없는 화면 → None")
        check(d.detect(blank, 0) is None, "같은 시간을 넣어도 됨")
        d.close()
    else:
        print("(모델이 없어 모델 검사는 건너뜀: python src/get_models.py hand)")

    print(f"hand_mp self-test OK ({checks} checks)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MediaPipe 손 판별")
    ap.add_argument("--test", action="store_true", help="웹캠 없이 자체 검사")
    if ap.parse_args().test:
        sys.exit(self_test())
    print("이 파일은 판별 함수 모음이에요. 게임은 python src/game.py, 검사는 --test")
