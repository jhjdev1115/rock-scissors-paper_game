"""3편 손 모양 판별: 피부색으로 손만 남기고, 손가락 사이 골짜기 수로 rock / scissors / paper를 정한다.

    python src/hand.py --test      # 웹캠 없이 자체 검사

학습한 모델 없이 OpenCV 기본 기능만 쓴다:
    색 바꾸기(cvtColor) → 색 범위로 거르기(inRange) → 잡티 지우기(morphologyEx)
    → 윤곽선(findContours) → 볼록 껍질(convexHull) → 볼록 결함(convexityDefects) = 손가락 사이 골짜기
"""
import argparse
import math
import sys

import cv2
import numpy as np

# 피부색 HSV 범위 기본값. 공식 값이 아니라 흔히 쓰는 경험값이다.
# 조명·피부색마다 다르니 game.py에서 c 키로 내 손에 맞게 다시 잡는다.
DEFAULT_LOWER = (0, 30, 60)
DEFAULT_UPPER = (20, 160, 255)

# 골짜기로 셀 조건(모두 경험값):
#   각도가 90도보다 좁고, 손 너비의 20%보다 깊고, 손의 위쪽 70% 안에 있을 것(아래는 손목·팔)
MAX_VALLEY_ANGLE = 90
MIN_DEPTH_RATIO = 0.2
MAX_VALLEY_Y = 0.7
ROCK_SOLIDITY = 0.85             # 넓이 / 볼록 껍질 넓이가 이 이상이면 꽉 찬 덩어리 = 주먹
MIN_AREA_RATIO = 0.05            # 상자 넓이의 5%보다 작은 덩어리는 손으로 보지 않는다

OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # 크면 손가락 사이 틈까지 메운다


def skin_mask(bgr, lower=DEFAULT_LOWER, upper=DEFAULT_UPPER):
    """피부색만 흰색(255), 나머지는 검은색(0)인 흑백 사진"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN_KERNEL)     # 작은 점 지우기
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_KERNEL)   # 손 안의 작은 구멍 메우기
    return mask


def calibrate(sample_bgr, margin=(6, 40, 50)):
    """손바닥을 찍은 작은 사진에서 피부색 범위를 잡는다(5%~95% 값에 여유를 더함)"""
    hsv = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    lo = np.percentile(hsv, 5, axis=0) - margin
    hi = np.percentile(hsv, 95, axis=0) + margin
    # shortcut: 빨강 쪽(H가 179 근처)으로 넘어가는 피부는 다루지 않는다. 그런 조명이면 범위를 손으로 고친다
    lo = np.clip(lo, 0, [179, 255, 255]).astype(int)
    hi = np.clip(hi, 0, [179, 255, 255]).astype(int)
    return tuple(int(v) for v in lo), tuple(int(v) for v in hi)


def largest_contour(mask):
    """가장 큰 덩어리의 윤곽선. 너무 작으면 None"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # 4.x는 값 2개
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < MIN_AREA_RATIO * mask.shape[0] * mask.shape[1]:
        return None
    return c


def find_valleys(contour):
    """손가락 사이 골짜기 점들(가장 깊은 점 좌표)"""
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return []
    try:
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:            # 윤곽선이 꼬이면 껍질 순서 오류가 난다. 정렬해서 한 번 더
        defects = cv2.convexityDefects(contour, np.sort(hull, axis=0))
    if defects is None:
        return []
    _, y, w, h = cv2.boundingRect(contour)
    valleys = []
    for s, e, f, d in defects.reshape(-1, 4):    # 4.x는 (N, 1, 4), 5.x는 (N, 4)라서 모양을 맞춘다
        start, end, far = contour[s][0], contour[e][0], contour[f][0]
        a = np.linalg.norm(end - start)
        b = np.linalg.norm(far - start)
        c = np.linalg.norm(end - far)
        if b == 0 or c == 0:
            continue
        cos = np.clip((b * b + c * c - a * a) / (2 * b * c), -1, 1)
        angle = math.degrees(math.acos(cos))
        depth = d / 256.0            # convexityDefects의 깊이는 256배 된 정수
        if angle < MAX_VALLEY_ANGLE and depth > MIN_DEPTH_RATIO * w and far[1] < y + MAX_VALLEY_Y * h:
            valleys.append((int(far[0]), int(far[1])))
    return valleys


def solidity(contour):
    """넓이 / 볼록 껍질 넓이. 주먹처럼 꽉 찬 덩어리일수록 1에 가깝다"""
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    return cv2.contourArea(contour) / hull_area if hull_area else 0.0


def classify_contour(contour):
    """꽉 찬 덩어리면 rock. 아니면 골짜기 0개 rock, 1개 scissors, 2개 이상 paper"""
    if solidity(contour) >= ROCK_SOLIDITY:
        return "rock"
    n = len(find_valleys(contour))
    if n == 0:
        return "rock"
    return "scissors" if n == 1 else "paper"


def classify(bgr, lower=DEFAULT_LOWER, upper=DEFAULT_UPPER):
    """(판정, 마스크, 윤곽선, 골짜기 점들). 손이 없으면 판정은 None"""
    mask = skin_mask(bgr, lower, upper)
    c = largest_contour(mask)
    if c is None:
        return None, mask, None, []
    return classify_contour(c), mask, c, find_valleys(c)


def judge(player, computer):
    """플레이어 기준 승패: "win" / "lose" / "draw" """
    if player == computer:
        return "draw"
    beats = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
    return "win" if beats[player] == computer else "lose"


# ---- 웹캠 없이 하는 자체 검사 ----
def draw_hand(fingers, size=(400, 400), color=255, bg=0, arm=True):
    """손 그림: 손바닥 + 손가락 fingers개 + (팔). 각도는 손가락 사이를 벌린 정도"""
    img = np.full((size[1], size[0]) if np.isscalar(color) else (size[1], size[0], 3), bg, np.uint8)
    cx, cy = size[0] // 2, size[1] // 2 + 60
    cv2.ellipse(img, (cx, cy), (85, 70), 0, 0, 360, color, -1)       # 손바닥
    if arm:
        cv2.rectangle(img, (cx - 45, cy), (cx + 45, size[1]), color, -1)  # 팔목
    angles = {0: [], 2: [-14, 14], 5: [-60, -28, -8, 12, 34]}[fingers]
    for a in angles:
        t = math.radians(a)
        tip = (int(cx + 170 * math.sin(t)), int(cy - 170 * math.cos(t)))
        cv2.line(img, (cx, cy - 20), tip, color, 30)
    return img


def self_test():
    checks = 0

    def check(cond, msg):
        nonlocal checks
        if not cond:
            raise AssertionError(msg)
        checks += 1

    # 승패 9가지
    table = {("rock", "rock"): "draw", ("rock", "scissors"): "win", ("rock", "paper"): "lose",
             ("scissors", "rock"): "lose", ("scissors", "scissors"): "draw", ("scissors", "paper"): "win",
             ("paper", "rock"): "win", ("paper", "scissors"): "lose", ("paper", "paper"): "draw"}
    for (p, c), want in table.items():
        check(judge(p, c) == want, f"judge {p} vs {c}")

    # 흑백 손 그림으로 판별(팔 있음·없음)
    for fingers, want in ((0, "rock"), (2, "scissors"), (5, "paper")):
        for arm in (True, False):
            c = largest_contour(draw_hand(fingers, arm=arm))
            check(c is not None and classify_contour(c) == want, f"{fingers}손가락(팔 {arm}) → {want}")

    # 피부색 손을 파란 배경에 그려서 색 거르기부터 전부
    skin, blue = (120, 160, 210), (200, 120, 60)      # B, G, R
    for fingers, want in ((0, "rock"), (2, "scissors"), (5, "paper")):
        img = draw_hand(fingers, color=skin, bg=0)
        img[np.all(img == 0, axis=2)] = blue
        got, mask, _, _ = classify(img)
        check(got == want, f"색 사진 {fingers}손가락 → {want} (got {got})")
        check(mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 255}, "마스크는 0과 255만")

    # 손이 없으면 None
    empty = np.full((400, 400, 3), blue, np.uint8)
    check(classify(empty)[0] is None, "손 없음 → None")

    # 보정: 피부 조각에서 잡은 범위 안에 그 피부색이 들어 있어야 함
    patch = np.full((40, 40, 3), skin, np.uint8)
    lo, hi = calibrate(patch)
    h, s, v = cv2.cvtColor(np.uint8([[skin]]), cv2.COLOR_BGR2HSV)[0, 0]
    check(lo[0] <= h <= hi[0] and lo[1] <= s <= hi[1] and lo[2] <= v <= hi[2], "보정 범위에 피부색 포함")
    img = draw_hand(5, color=skin, bg=0)
    img[np.all(img == 0, axis=2)] = blue
    check(classify(img, lo, hi)[0] == "paper", "보정한 범위로도 paper")

    print(f"hand self-test OK ({checks} checks)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="3편 손 모양 판별")
    ap.add_argument("--test", action="store_true", help="웹캠 없이 자체 검사")
    args = ap.parse_args()
    if args.test:
        sys.exit(self_test())
    print("이 파일은 판별 함수 모음이에요. 게임은 python src/game.py, 검사는 --test")
