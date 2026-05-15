#!/usr/bin/env python3
"""Cat detector using OpenCV and a Logitech USB webcam.

Run:
    python3 cat_detector.py

Requirements:
    sudo apt update && sudo apt install -y python3-opencv python3-pip
    python3 -m pip install opencv-python

If you need to specify a different camera index, pass it as the first argument:
    python3 cat_detector.py 1
"""

import os
import sys
import urllib.request
import cv2

CASCADE_FILENAME = "haarcascade_frontalcatface.xml"
CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalcatface.xml"
)


def fetch_cascade(dest_path: str) -> None:
    """Download the cascade classifier XML if not already available."""
    print(f"Downloading cat cascade to: {dest_path}")
    try:
        urllib.request.urlretrieve(CASCADE_URL, dest_path)
        print("Download complete.")
    except Exception as exc:
        raise RuntimeError(
            f"Could not download cascade classifier from {CASCADE_URL}: {exc}"
        )


def get_cascade_path() -> str:
    """Locate or retrieve the cat face cascade classifier."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    local_path = os.path.join(script_dir, CASCADE_FILENAME)

    if os.path.exists(local_path):
        return local_path

    packaged_path = os.path.join(cv2.data.haarcascades, CASCADE_FILENAME)
    if os.path.exists(packaged_path):
        return packaged_path

    fetch_cascade(local_path)
    if os.path.exists(local_path):
        return local_path

    raise FileNotFoundError(
        f"Unable to locate or download cascade classifier: {CASCADE_FILENAME}"
    )


def main() -> None:
    camera_index = 0
    if len(sys.argv) > 1:
        try:
            camera_index = int(sys.argv[1])
        except ValueError:
            print("Camera index must be an integer.")
            sys.exit(1)

    cascade_path = get_cascade_path()
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Failed to load cascade classifier from {cascade_path}")

    print(f"Using cascade classifier: {cascade_path}")
    print(f"Opening camera index {camera_index}...")

    cap = cv2.VideoCapture(camera_index, cv2.CAP_ANY)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {camera_index}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame capture failed, retrying...")
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cats = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(75, 75),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )

            found = len(cats) > 0
            status = "Cat detected!" if found else "No cat visible"
            color = (0, 255, 0) if found else (0, 165, 255)

            for (x, y, w, h) in cats:
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            cv2.putText(
                frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Cat Detector", frame)

            if found:
                print("Cat detected in frame.")

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                print("Exiting.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
