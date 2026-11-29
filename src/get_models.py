"""모델 파일 받기. 받은 파일은 models/에 두고 Git에는 올리지 않는다.

    python src/get_models.py hand     # MediaPipe 손 모델(약 7.8MB)
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path("models")
# 이름: (주소, 바이트 수, sha256). 주소는 MediaPipe Hand Landmarker 공식 문서에 걸린 링크(Apache-2.0)
MODELS = {
    "hand": ("https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task",
             7819105, "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
             "hand_landmarker.task"),
}


def ok(path, size, sha):
    return path.exists() and path.stat().st_size == size and hashlib.sha256(path.read_bytes()).hexdigest() == sha


def get(name):
    url, size, sha, filename = MODELS[name]
    path = MODELS_DIR / filename
    if ok(path, size, sha):
        print(f"이미 있어요: {path}")
        return path
    MODELS_DIR.mkdir(exist_ok=True)
    print(f"받는 중: {url}")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    if not ok(tmp, size, sha):     # 중간에 끊기거나 다른 파일이면 쓰지 않는다
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"받은 파일이 예상과 달라요(크기·해시). 다시 실행해 보세요: {url}")
    tmp.rename(path)
    print(f"완료: {path} ({size:,} bytes)")
    return path


if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    for n in names:
        if n not in MODELS:
            raise SystemExit(f"모르는 모델: {n} (가능: {', '.join(MODELS)})")
        get(n)
