from unittest import TestCase

import cv2 as cv
import numpy as np

from animate_car import detect_car


class CarTest(TestCase):
    def test_detects_wheels_on_shifted_car(self):
        image = np.full((400, 640, 3), 255, np.uint8)
        cv.rectangle(image, (50, 120), (450, 225), (0, 0, 0), 3)
        for x in (120, 380):
            cv.circle(image, (x, 225), 32, (0, 0, 0), -1, cv.LINE_AA)
            cv.circle(image, (x, 225), 22, (255, 255, 255), -1, cv.LINE_AA)
        (left, top, _, _), _, wheels = detect_car(image)
        for expected, (x, y, _) in zip((120, 380), sorted(wheels), strict=True):
            self.assertAlmostEqual(left + x, expected, delta=4)
            self.assertAlmostEqual(top + y, 225, delta=4)
