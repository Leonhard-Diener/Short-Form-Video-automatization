import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from generate_smiley import OUTPUT, PROMPT
from models.qwen import local_server, qwen

FPS = 30
OPTIONS = {'direction': ['left', 'right'], 'speed': ['slow', 'medium', 'fast'],
           'motion': ['accelerate', 'cruise', 'brake'], 'seconds': [3, 4, 5, 6]}


def plan_drive(instruction):
    schema = {'type': 'object', 'required': list(OPTIONS), 'additionalProperties': False,
              'properties': {key: {'enum': values} for key, values in OPTIONS.items()}}
    with local_server() as endpoint:
        plan = qwen(endpoint, 'Plan a side-view driving shot from the scene and instruction. '
                    'Choose the screen direction, speed, motion and duration in seconds. '
                    'Return only JSON.', schema=schema, scene=PROMPT, instruction=instruction)
    if any(plan.get(k) not in choices for k, choices in OPTIONS.items()):
        raise ValueError(f'Ungültiger Fahrplan: {plan}')
    return plan


def detect_car(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # shortcut: assumes dark, closed outlines. Use segmentation for photos or borderless art.
    ink = cv.morphologyEx(cv.inRange(gray, 0, 40), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours = cv.findContours(ink, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    filled = cv.drawContours(np.zeros_like(gray), contours, -1, 255, -1)
    filled = cv.morphologyEx(filled, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    contours = cv.findContours(filled, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    car = max(contours, key=cv.contourArea, default=None)
    if car is None:
        raise ValueError('Keine geschlossene Fahrzeugkontur gefunden.')
    x, y, w, h = cv.boundingRect(car)
    if w < image.shape[1] / 3 or w < h or y < 10 or y + h >= len(image) - 5:
        raise ValueError('Eine freistehende Seitenansicht mit Platz oben und unten verwenden.')
    crop = gray[y:y+h, x:x+w]
    circles = cv.HoughCircles(cv.medianBlur(crop, 5), cv.HOUGH_GRADIENT, 1, w / 3,
                              param1=90, param2=30, minRadius=h // 10, maxRadius=h // 3)
    wheels = [] if circles is None else [(round(float(a)), round(float(b)), float(r))
                                         for a, b, r in circles[0] if b > h * .6]
    if len(wheels) != 2 or abs(wheels[0][1] - wheels[1][1]) > h / 8:
        raise ValueError('Zwei sichtbare Räder werden benötigt.')
    mask = cv.drawContours(np.zeros_like(gray), [car], 0, 255, -1)
    return (x, y, w, h), mask[y:y+h, x:x+w], wheels


def frames(image, detected, plan):
    (x, y, w, h), mask, wheels = detected
    height, width = image.shape[:2]
    body = image[y:y+h, x:x+w]
    radius = sum(r for _, _, r in wheels) / 2
    # Rebuild the hidden strip from clear scenery above and road below the car.
    horizon = int(y + h - radius * 1.4)
    forest = cv.resize(image[:y-2], (width, horizon))
    road = cv.resize(image[y+h+3:], (width, height - horizon))
    speed = width * {'slow': .4, 'medium': .8, 'fast': 1.3}[plan['speed']]
    speed *= 1 if plan['direction'] == 'right' else -1
    duration = plan['seconds']
    for i in range(FPS * duration):
        t = i / FPS
        ramp = t * t / (2 * duration)
        distance = speed * {'accelerate': ramp, 'brake': t - ramp, 'cruise': t}[plan['motion']]
        shift = round(width * .06 * math.tanh(distance / width))
        travel = distance - shift
        frame = np.vstack((np.roll(forest, -round(travel * .55), axis=1),
                           np.roll(road, -round(travel), axis=1)))
        # Lane markings give the camera a visible reference for speed.
        for start in range(-round(travel) % (width // 2) - width // 2, width, width // 2):
            cv.line(frame, (start, height * 4 // 5), (start + width // 5, height * 4 // 5),
                    (215, 220, 225), max(1, height // 90), cv.LINE_AA)
        left = max(0, min(width - w, x + shift))
        cv.ellipse(frame, (left + w // 2, y + h - h // 22), (w // 2, h // 20),
                   0, 0, 360, (75, 76, 80), -1, cv.LINE_AA)
        moving = body.copy()
        for a, b, r in wheels:
            matrix = cv.getRotationMatrix2D((a, b), -math.degrees(distance / radius), 1)
            rotated = cv.warpAffine(body, matrix, (w, h))
            disc = cv.circle(np.zeros_like(mask), (a, b), int(.8 * r), 255, -1)
            cv.copyTo(rotated, disc, moving)
        cv.copyTo(moving, mask, frame[y:y+h, left:left+w])
        yield frame


def animate(instruction):
    image = cv.imread(str(OUTPUT))
    if image is None:
        raise FileNotFoundError(OUTPUT)
    detected = detect_car(image)
    plan = plan_drive(instruction)
    print(plan)
    height, width = image.shape[:2]
    output = OUTPUT.with_name('drive.mp4')
    with TemporaryDirectory(dir=output.parent) as tmp:
        video = Path(tmp) / output.name
        cmd = ['ffmpeg', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
               '-s', f'{width}x{height}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin:
                for frame in frames(image, detected, plan):
                    encoder.stdin.write(frame.tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, cmd)
        video.replace(output)
    print(output)


if __name__ == '__main__':
    animate(' '.join(sys.argv[1:]) or 'Das Auto fährt nach rechts los und beschleunigt durch den Wald.')
