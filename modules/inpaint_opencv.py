import cv2
import numpy as np

METHODS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


def inpaint(image, mask, method, radius):
    result = image.copy()
    if not cv2.countNonZero(mask):
        return result
    prediction = cv2.inpaint(image, mask, radius, METHODS[method])
    selected = mask > 0
    result[selected] = prediction[selected]
    return result
