# 웹캠 가위바위보 게임 (OpenCV + MediaPipe)

웹캠 앞에서 손 모양(바위·가위·보)을 내면 컴퓨터가 알아보고 승부를 하는 프로그램입니다.
유튜브 강의 시리즈 **[SWTT] OpenCV로 시작하는 컴퓨터 비전**의 3편 "가위바위보 게임 만들기" 예제 코드입니다.

- OpenCV: 웹캠 프레임 읽기, 색 순서 바꾸기(BGR → RGB), 화면에 점·글자 그리기
- MediaPipe Hand Landmarker: 손의 점 21개 찾기(이미 학습된 모델을 받아서 실행만 합니다)
- 판정 규칙: 편 손가락 수로 바위·가위·보를 정하는 직접 짠 규칙

학습이나 GPU 없이 노트북 CPU로 동작합니다. 웹캠 영상이나 사진을 파일로 저장하지 않습니다.

## 준비물
- Python 3.12 이상(3.14 권장)
- 웹캠
- 맥은 macOS 15 이상(OpenCV 5.1 설치 파일 기준), 윈도우 x64·ARM, 리눅스
- 인텔 맥은 MediaPipe 설치 파일이 없어서 아래 "OpenCV만 쓰는 방식"만 쓸 수 있습니다

## 코드 받기
둘 중 하나로 받습니다.

```bash
git clone https://github.com/jhjdev1115/rock-scissors-paper_game.git   # Git으로 받기
cd rock-scissors-paper_game                                             # 받은 폴더로 이동
```

Git이 없으면 이 페이지 위쪽 초록색 **Code** 버튼 → **Download ZIP**으로 받아 압축을 풀고, 터미널에서 그 폴더로 이동합니다.

## 설치
받은 폴더(맨 위 폴더)에서 차례로 실행합니다.

```bash
python3 -m venv .venv                      # 가상환경 만들기
source .venv/bin/activate                  # 가상환경 켜기 (윈도우: .venv\Scripts\activate)
python -m pip uninstall -y opencv-python   # 다른 OpenCV 패키지가 있으면 먼저 지우기 (없으면 건너뜀 안내가 나옵니다)
python -m pip install opencv-contrib-python==5.1.0.95 mediapipe==1.2.3
python src/get_models.py hand              # 손 모델 받기 (약 7.8MB, models/ 폴더)
```

- OpenCV 패키지(opencv-python, opencv-contrib-python 등)는 모두 `cv2`라는 같은 이름을 씁니다. 한 가상환경에 하나만 설치하세요.
- 순서가 중요합니다. 설치를 먼저 하고 나중에 다른 OpenCV를 지우면 `cv2` 파일이 함께 지워질 수 있습니다. 그때는 `python -m pip install --force-reinstall --no-deps opencv-contrib-python==5.1.0.95`로 다시 설치합니다.
- 인텔 맥은 `python -m pip install opencv-contrib-python==5.1.0.95`만 설치하고 `--hand cv`로 실행합니다.

설치 확인(웹캠 없이 자체 검사):

```bash
python src/hand_mp.py --test
python src/game.py --test
```

## 실행
```bash
python src/game.py                 # MediaPipe 손 인식(기본)
python src/game.py --hand cv       # OpenCV만 쓰는 피부색 방식(손을 초록 상자 안에)
python src/game.py --camera 1      # 다른 웹캠
```

| 키 | 하는 일 |
|---|---|
| SPACE | 한 판 시작 (3, 2, 1 → SHOOT → 결과) |
| d | 손의 점과 선 보이기·숨기기 |
| c | 상자 가운데 손바닥 색으로 피부색 범위 다시 맞추기 (`--hand cv`에서만) |
| q / Esc | 종료 |

키가 반응하지 않으면 게임 창을 한 번 클릭하고, 입력기를 영어로 바꿔 주세요. 맥에서 처음 실행할 때 카메라 권한을 허용해야 합니다.

## 판정 방법
- 손목→손끝 거리가 손목→가운데 마디 거리의 1.1배보다 길면 편 손가락으로 봅니다(1.1은 해 보면서 정한 값). 엄지는 세지 않습니다.
- 편 손가락 0개 = 바위, 검지·중지만 = 가위, 3개 이상 = 보, 그 밖의 모양은 판정하지 않습니다.
- SHOOT 뒤 0.6초 동안 나온 판정 중 가장 많은 것을 내 손으로 정합니다. 판정이 한 번도 없으면 TRY AGAIN.
- 컴퓨터는 내 손과 상관없이 무작위로 고릅니다.

`--hand cv`는 모델 없이 피부색(HSV 범위) → 윤곽선 → 손가락 사이 골짜기 수로 판정합니다. 피부색 범위와 골짜기 조건은 경험값이라 조명과 배경에 따라 크게 흔들립니다. 그래서 기본은 MediaPipe입니다.

## 파일
| 파일 | 역할 |
|---|---|
| `src/game.py` | 게임 진행(카운트다운·다수결·승패·점수)과 화면 그리기 |
| `src/hand_mp.py` | MediaPipe Hand Landmarker로 손의 점 21개 찾기, 바위·가위·보 판정 |
| `src/hand.py` | OpenCV만 쓰는 피부색 방식 판정 |
| `src/get_models.py` | 손 모델 받기(파일 크기·해시 확인) |

## 출처와 라이선스
- 이 레포의 코드: Apache License 2.0 (`LICENSE`)
- OpenCV: Apache License 2.0 — https://github.com/opencv/opencv
- MediaPipe: Apache License 2.0 — https://github.com/google-ai-edge/mediapipe
- 손 모델 `hand_landmarker.task`: MediaPipe Hand Landmarker 모델(Apache-2.0). 레포에 넣지 않고 `src/get_models.py`로 받습니다. 문서: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
- 코드는 AI 코딩 도구 Claude Code와 함께 만들었습니다.
