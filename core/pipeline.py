from dataclasses import asdict
from hashlib import sha256
import json

import cv2

from modules import mask_generator, mask_validator, quality_checker, red_overlay_detector
from modules import telemetry_classifier
from modules.image_loader import artifact_path, atomic_write, decode_image, save_image
from modules.text_detector import PaddleAdapter, detect_text


_ARTIFACTS = {
    "final": ("masks/final", ".png"),
    "text": ("masks/text", ".png"),
    "red_box": ("masks/red_box", ".png"),
    "edges": ("masks/red_edges", ".png"),
    "labels": ("masks/red_labels", ".png"),
    "preview": ("preview", ".jpg"),
    "details": ("details", ".json"),
}


def outputs(root, relative):
    return {name: artifact_path(root, directory, relative, suffix)
            for name, (directory, suffix) in _ARTIFACTS.items()}


def expected_outputs(settings):
    names = {"final", "details"}
    if settings["mask"]["save_intermediate_masks"]:
        names.update(("text", "red_box", "edges", "labels"))
    if settings["quality"]["generate_preview"]:
        names.add("preview")
    return names


def detection_details(relative, loaded, file_hash, config_hash, texts, telemetry, overlay, ratio):
    return {
        "width": loaded.width, "height": loaded.height, "channels": loaded.channels,
        "ocr_count": len(texts), "telemetry_count": len(telemetry.accepted),
        "red_box_count": len(overlay.boxes), "mask_ratio": ratio,
        "file": relative.as_posix(), "file_hash": file_hash, "config_hash": config_hash,
        "stored_width": loaded.stored_width, "stored_height": loaded.stored_height,
        "exif_orientation": loaded.exif_orientation, "status": "detected",
        "ocr": [item.as_dict() for item in texts],
        "telemetry_groups": [[item.as_dict() for item in group] for group in telemetry.groups],
        "red_boxes": [asdict(box) for box in overlay.boxes],
        "red_labels": [item.as_dict() for item in overlay.labels],
    }


class Pipeline:
    def __init__(self, settings, adapter=None):
        self.settings = settings
        self.adapter = adapter
        if adapter is None and settings["ocr"]["enabled"]:
            self.adapter = PaddleAdapter(settings["ocr"])

    def locate(self, image):
        settings = self.settings
        white = telemetry_classifier.white_pixels(image, settings["telemetry"])
        red = red_overlay_detector.red_pixels(image, settings["red_overlay"])
        texts = detect_text(image, settings["ocr"], self.adapter, white, red)
        telemetry = telemetry_classifier.TelemetryResult()
        if settings["telemetry"]["enabled"]:
            telemetry = telemetry_classifier.classify(
                texts, white, settings["telemetry"], settings["ocr"]["confidence_threshold"]
            )
        overlay = red_overlay_detector.detect(red, texts, settings["red_overlay"], image=image)
        return white, red, texts, telemetry, overlay

    def process(self, relative, buffer, file_hash, config_hash):
        settings = self.settings
        loaded = decode_image(buffer)
        image = loaded.bgr
        white, red, texts, telemetry, overlay = self.locate(image)
        masks = mask_generator.generate(white, red, telemetry, overlay, settings["mask"])
        final = masks.final
        if not mask_validator.within_mask_limits(
                image.shape, final, overlay.boxes, settings["quality"], settings["mask"], labels=overlay.labels):
            for mask in (masks.text, masks.edges, masks.labels, final):
                mask.fill(0)
            telemetry = telemetry_classifier.TelemetryResult()
            overlay = red_overlay_detector.RedResult()
        ratio = cv2.countNonZero(final) / final.size
        stats = dict(width=loaded.width, height=loaded.height, channels=loaded.channels,
                     ocr_count=len(texts), telemetry_count=len(telemetry.accepted),
                     red_box_count=len(overlay.boxes), mask_ratio=ratio)
        details = detection_details(
            relative, loaded, file_hash, config_hash, texts, telemetry, overlay,
            ratio,
        )
        files = outputs(settings.output, relative)
        needed = expected_outputs(settings)
        stats["mask_sha256"] = sha256(save_image(files["final"], final)).hexdigest()
        details["mask_sha256"] = stats["mask_sha256"]
        if "text" in needed:
            for name, mask in (("text", masks.text), ("edges", masks.edges),
                               ("labels", masks.labels), ("red_box", masks.red_box)):
                save_image(files[name], mask)
        if "preview" in needed:
            comparison = quality_checker.preview(image, final, overlay.boxes, settings["quality"])
            save_image(files["preview"], comparison)
        atomic_write(files["details"], json.dumps(details, ensure_ascii=False, indent=2).encode("utf-8"))
        return stats
