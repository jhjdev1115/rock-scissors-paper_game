"""3편 웹캠 가위바위보: 컴퓨터와 한 판씩 대결한다.

    python src/game.py                  # MediaPipe 손 인식(기본), 웹캠 0번
    python src/game.py --hand cv        # OpenCV 피부색 방식(손을 초록 상자 안에)
    python src/game.py --camera 1       # 다른 웹캠
    python src/game.py --test           # 웹캠 없이 자체 검사

키: SPACE 시작   d 인식 과정 보기   c 피부색 보정(--hand cv에서만)   q·ESC 끝
MediaPipe를 쓰려면 먼저: python -m pip install opencv-contrib-python==5.1.0.95 mediapipe==1.2.3, python src/get_models.py hand
얼굴은 화면에 나오지 않게 목 아래만 찍는다.
"""
import argparse
import random
import sys
import time
from collections import Counter

import cv2
import numpy as np

import hand

WIN = "rock paper scissors"
GESTURES = ["rock", "scissors", "paper"]
COUNT_SEC = 3.0          # 3, 2, 1
SHOOT_SEC = 0.6          # 이 시간 동안 판정을 모아 가장 많이 나온 것으로 정한다(손 흔들림 대비)
RESULT_SEC = 2.5
ROI = (0.55, 0.15, 0.95, 0.85)   # --hand cv의 손 상자(화면 비율: 왼쪽, 위, 오른쪽, 아래)
FONT = cv2.FONT_HERSHEY_SIMPLEX
# MediaPipe 점 21개를 잇는 선(손가락마다 손목→끝)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


class Game:
    """시간으로 움직이는 상태 기계: ready → countdown → shoot → result → ready"""

    def __init__(self, rng=None):
        self.rng = rng or random.Random()
        self.state, self.t0 = "ready", 0.0
        self.votes = []
        self.player = self.cpu = self.outcome = None
        self.score = {"win": 0, "lose": 0, "draw": 0}

    def start(self, now):
        if self.state == "ready":
            self.state, self.t0 = "countdown", now

    def update(self, now, gesture):
        if self.state == "countdown" and now - self.t0 >= COUNT_SEC:
            self.state, self.t0, self.votes = "shoot", now, []
        if self.state == "shoot":
            if gesture:
                self.votes.append(gesture)
            if now - self.t0 >= SHOOT_SEC:
                self.finish(now)
        elif self.state == "result" and now - self.t0 >= RESULT_SEC:
            self.state = "ready"

    def finish(self, now):
        self.player = Counter(self.votes).most_common(1)[0][0] if self.votes else None
        self.cpu = self.rng.choice(GESTURES)      # 컴퓨터는 내 손을 본 뒤가 아니라 무작위로 고른다
        self.outcome = hand.judge(self.player, self.cpu) if self.player else None
        if self.outcome:
            self.score[self.outcome] += 1
        self.state, self.t0 = "result", now

    def count(self, now):
        return max(1, 3 - int(now - self.t0))


def roi_rect(w, h):
    x0, y0, x1, y1 = ROI
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def put(img, text, org, scale, color, thick=2):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


class CvHand:
    """OpenCV 피부색 방식: 초록 상자 안의 손만 본다"""
    needs_box = True

    def __init__(self):
        self.lower, self.upper = hand.DEFAULT_LOWER, hand.DEFAULT_UPPER

    def __call__(self, frame, now):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = roi_rect(w, h)
        gesture, mask, contour, valleys = hand.classify(frame[y0:y1, x0:x1], self.lower, self.upper)

        def debug(img):
            small = cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), (w // 4, mask.shape[0] * (w // 4) // mask.shape[1]))
            img[80:80 + small.shape[0], 10:10 + small.shape[1]] = small
            if contour is not None:
                cv2.drawContours(img, [contour + (x0, y0)], -1, (255, 200, 0), 2)
                for vx, vy in valleys:
                    cv2.circle(img, (vx + x0, vy + y0), 10, (0, 0, 255), -1)
                put(img, f"valleys {len(valleys)}  solid {hand.solidity(contour):.2f}", (x0, y1 + 40), 0.8, (255, 255, 255))
        return gesture, debug

    def calibrate(self, frame):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = roi_rect(w, h)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        self.lower, self.upper = hand.calibrate(frame[cy - 30:cy + 30, cx - 30:cx + 30])
        return self.lower, self.upper


class MpHand:
    """MediaPipe 방식: 화면 어디에 있든 손 하나를 찾는다"""
    needs_box = False

    def __init__(self, detector=None):
        import hand_mp                      # mediapipe가 없을 때도 --hand cv는 돌도록 여기서 불러온다
        self.hand_mp = hand_mp
        self.detector = detector or hand_mp.Detector()

    def __call__(self, frame, now):
        points = self.detector.detect(frame, now * 1000)
        gesture = self.hand_mp.classify_points(points) if points else None

        def debug(img):
            if points:
                for a, b in BONES:
                    cv2.line(img, tuple(map(int, points[a])), tuple(map(int, points[b])), (255, 200, 0), 2)
                for x, y in points:
                    cv2.circle(img, (int(x), int(y)), 5, (0, 0, 255), -1)
        return gesture, debug

    def calibrate(self, frame):
        return None


def render(frame, game, now, gesture, debug, show_debug, needs_box):
    """화면에는 판정·카운트다운·결과·점수만. 인식 과정은 d 키로 켰을 때만"""
    h, w = frame.shape[:2]
    if needs_box:
        x0, y0, x1, y1 = roi_rect(w, h)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 0), 3)
    if show_debug:
        debug(frame)
    put(frame, (gesture or "-").upper(), (w - 330, 60), 1.6, (255, 255, 255), 3)
    s = game.score
    put(frame, f"WIN {s['win']}   LOSE {s['lose']}   DRAW {s['draw']}", (20, h - 30), 1.0, (255, 255, 255))
    if game.state == "ready":
        put(frame, "Press SPACE", (20, 55), 1.4, (0, 255, 255), 3)
    elif game.state == "countdown":
        put(frame, str(game.count(now)), (w // 2 - 60, h // 2 + 80), 6.0, (0, 255, 255), 12)
    elif game.state == "shoot":
        put(frame, "SHOOT!", (w // 2 - 230, h // 2 + 40), 3.0, (0, 0, 255), 8)
    else:
        put(frame, f"YOU {(game.player or '?').upper()}", (20, h // 2 - 60), 1.6, (255, 255, 255), 3)
        put(frame, f"CPU {game.cpu.upper()}", (20, h // 2 + 10), 1.6, (255, 255, 255), 3)
        text, color = {"win": ("YOU WIN!", (0, 255, 0)), "lose": ("YOU LOSE", (0, 0, 255)),
                       "draw": ("DRAW", (0, 255, 255)), None: ("TRY AGAIN", (200, 200, 200))}[game.outcome]
        put(frame, text, (20, h // 2 + 100), 2.0, color, 5)
    return frame


def step(frame, game, now, hand_fn, show_debug=False):
    """웹캠 한 장을 받아 판정하고 게임을 한 칸 진행한 뒤 그린 화면을 돌려준다"""
    gesture, debug = hand_fn(frame, now)
    game.update(now, gesture)
    return render(frame, game, now, gesture, debug, show_debug, hand_fn.needs_box)


def run(camera, mode):
    hand_fn = MpHand() if mode == "mp" else CvHand()
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"웹캠 {camera}번을 못 열었어요. 다른 번호는 --camera 1, 맥은 카메라 권한도 확인하세요.")
        return 1
    game, show_debug = Game(), False
    while True:
        ok, frame = cap.read()
        if not ok:
            print("웹캠 화면을 못 읽었어요.")
            break
        frame = cv2.flip(frame, 1)          # 거울처럼 좌우를 뒤집는다
        now = time.monotonic()
        cv2.imshow(WIN, step(frame, game, now, hand_fn, show_debug))
        key = cv2.waitKey(1) & 0xFF
        if ord("A") <= key <= ord("Z"):
            key += 32                       # Caps Lock이 켜져도 같은 키로(D → d)
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            game.start(now)
        elif key == ord("d"):
            show_debug = not show_debug
        elif key == ord("c") and mode == "cv":
            print("피부색 범위:", hand_fn.calibrate(frame))
    cap.release()
    cv2.destroyAllWindows()
    return 0


# ---- 웹캠 없이 하는 자체 검사 ----
def fake_frame(fingers, w=1280, h=720):
    """손 상자 안에 피부색 손 그림을 넣은 가짜 웹캠 화면(--hand cv 검사용)"""
    frame = np.full((h, w, 3), (200, 120, 60), np.uint8)
    x0, y0, x1, y1 = roi_rect(w, h)
    if fingers is not None:
        hand_img = hand.draw_hand(fingers, size=(x1 - x0, y1 - y0), color=(120, 160, 210), bg=0)
        region = frame[y0:y1, x0:x1]
        on = np.any(hand_img > 0, axis=2)
        region[on] = hand_img[on]
    return frame


class FakeHand:
    """정해 둔 판정을 차례로 돌려주는 가짜 손(상태 기계 검사용)"""
    needs_box = False

    def __init__(self, seq):
        self.seq = list(seq)

    def __call__(self, frame, now):
        return (self.seq.pop(0) if self.seq else None), (lambda img: None)


def self_test():
    checks = 0

    def check(cond, msg):
        nonlocal checks
        if not cond:
            raise AssertionError(msg)
        checks += 1

    # OpenCV 방식: 가짜 화면 판별
    cv_hand = CvHand()
    frames = {f: fake_frame(f) for f in (None, 0, 2, 5)}
    for f, want in ((0, "rock"), (2, "scissors"), (5, "paper"), (None, None)):
        check(cv_hand(frames[f], 0)[0] == want, f"cv 가짜 화면 {f} → {want}")
    for show in (False, True):
        check(step(frames[2].copy(), Game(), 0, cv_hand, show).shape == (720, 1280, 3), "cv 그리기")
    cv_hand.calibrate(frames[0])
    check(cv_hand(frames[0], 0)[0] == "rock", "보정 뒤에도 rock")

    # 한 판: ready → countdown → shoot → result → ready
    g, t = Game(rng=random.Random(0)), 100.0
    blank = np.zeros((720, 1280, 3), np.uint8)
    step(blank.copy(), g, t, FakeHand(["paper"]))
    check(g.state == "ready", "처음은 ready")
    g.start(t)
    for dt, n in ((0.1, 3), (1.1, 2), (2.2, 1)):
        step(blank.copy(), g, t + dt, FakeHand(["paper"]))
        check(g.state == "countdown" and g.count(t + dt) == n, f"카운트 {n}")
    step(blank.copy(), g, t + 3.05, FakeHand(["paper"]))
    check(g.state == "shoot", "3초 뒤 shoot")
    for k in range(7):                       # 3.1초 ~ 3.7초: 0.6초 모은 뒤 결과로
        step(blank.copy(), g, t + 3.1 + k * 0.1, FakeHand(["paper"]))
    check(g.state == "result" and g.player == "paper", "판정 paper")
    check(g.outcome == hand.judge("paper", g.cpu) and sum(g.score.values()) == 1, "점수 1판")
    step(blank.copy(), g, t + 3.7 + RESULT_SEC, FakeHand([None]), True)
    check(g.state == "ready", "결과 뒤 ready")

    # 손이 없으면 TRY AGAIN, 점수는 그대로
    g.start(200.0)
    for k in range(50):
        step(blank.copy(), g, 200.0 + k * 0.1, FakeHand([None]))
    check(g.player is None and g.outcome is None and sum(g.score.values()) == 1, "손 없음 → 다시")

    # 흔들림: 대부분 scissors면 scissors
    g2 = Game(rng=random.Random(1))
    g2.state, g2.t0 = "shoot", 0.0
    for k, x in enumerate(["scissors", "scissors", "rock", "scissors", "scissors"]):
        g2.update(k * 0.1, x)
    g2.update(0.7, None)
    check(g2.player == "scissors", "많이 나온 판정으로")

    # 컴퓨터는 세 가지를 다 낸다
    g3, seen = Game(rng=random.Random(2)), set()
    for _ in range(60):
        g3.votes = ["rock"]
        g3.finish(0.0)
        seen.add(g3.cpu)
    check(seen == set(GESTURES), "컴퓨터 선택 3가지")

    # 모든 상태 그리기
    for state in ("ready", "countdown", "shoot", "result"):
        g.state, g.t0, g.cpu = state, 0.0, "rock"
        check(step(blank.copy(), g, 0.5, FakeHand(["rock"]), True).shape == (720, 1280, 3), f"{state} 그리기")

    # MediaPipe 방식: 설치·모델이 있으면 손 없는 화면에서 None
    try:
        import hand_mp
        if hand_mp.MODEL.exists():
            mp_hand = MpHand()
            gesture, debug = mp_hand(blank.copy(), 1.0)
            check(gesture is None, "mp 손 없음 → None")
            check(step(blank.copy(), Game(), 1.1, mp_hand, True).shape == (720, 1280, 3), "mp 그리기")
        else:
            print("(MediaPipe 모델이 없어 mp 검사는 건너뜀)")
    except ImportError:
        print("(mediapipe가 설치되지 않아 mp 검사는 건너뜀)")

    print(f"game self-test OK ({checks} checks)")
    return 0


def main():
    ap = argparse.ArgumentParser(description="웹캠 가위바위보")
    ap.add_argument("--hand", choices=["mp", "cv"], default="mp", help="손 인식 방식 (기본 mp)")
    ap.add_argument("--camera", type=int, default=0, help="웹캠 번호 (기본 0)")
    ap.add_argument("--test", action="store_true", help="웹캠 없이 자체 검사")
    args = ap.parse_args()
    return self_test() if args.test else run(args.camera, args.hand)


if __name__ == "__main__":
    sys.exit(main())
