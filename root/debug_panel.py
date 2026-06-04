"""Debug visualization helpers for OCR pipeline preview panels."""

import cv2
import numpy as np
from datetime import datetime
from pathlib import Path


def to_bgr(image):
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def fit_image(image, max_w, max_h):
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale >= 1.0:
        return image
    return cv2.resize(
        image,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA,
    )


def create_banner(image, text, color):
    h, w = image.shape[:2]
    banner = np.full((42, w, 3), color, dtype=np.uint8)
    cv2.putText(
        banner,
        text,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([banner, image])


def match_panel_heights(images):
    max_h = max(img.shape[0] for img in images)
    aligned = []
    for img in images:
        h, w = img.shape[:2]
        if h < max_h:
            pad = np.full((max_h - h, w, 3), 245, dtype=np.uint8)
            img = np.vstack([img, pad])
        aligned.append(img)
    return aligned


def create_divider(height):
    return np.full((height, 4, 3), 90, dtype=np.uint8)


def build_debug_panel(original, enhanced, binary, final, page_num, label, confidence):
    width, height = 500, 700

    original = fit_image(to_bgr(original), width, height)
    enhanced = fit_image(to_bgr(enhanced), width, height)
    binary = fit_image(to_bgr(binary), width, height)
    final = fit_image(to_bgr(final), width, height)

    original = create_banner(original, f"PAGE {page_num} | ORIGINAL", (40, 40, 180))
    enhanced = create_banner(enhanced, "ENHANCED", (60, 120, 60))
    binary = create_banner(binary, "BINARY", (120, 80, 20))
    final = create_banner(
        final,
        f"FINAL OCR | {label.upper()} | {confidence:.2f}",
        (150, 60, 150),
    )

    panels = match_panel_heights([original, enhanced, binary, final])
    divider = create_divider(panels[0].shape[0])

    return np.hstack([
        panels[0], divider,
        panels[1], divider,
        panels[2], divider,
        panels[3],
    ])


def save_preview(panel, stem, page_num):
    out_dir = Path("outputs/previews")
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%H%M%S")
    path = out_dir / f"{stem}_page{page_num}_{timestamp}.png"
    cv2.imwrite(str(path), panel)
    return str(path)


def print_quality_analysis(metrics, page_num):
    print(f"\n{'=' * 65}")
    print(f"PAGE {page_num} - QUALITY ANALYSIS")
    print(f"{'=' * 65}")
    print(f"Blur Score       : {metrics['blur_score']}")
    print(f"Noise Score      : {metrics['noise_score']}")
    print(f"Low Contrast     : {metrics['low_contrast']}")
    print(f"Shadow Detected  : {metrics['shadow_detected']}")
    print(f"Skew Angle       : {metrics['skew_angle']}")
    if metrics.get("orientation_angle"):
        print(f"Orientation      : {metrics['orientation_angle']}°")


def print_handwriting_analysis(result):
    print(f"\n{'-' * 65}")
    print("HANDWRITING ANALYSIS")
    print(f"{'-' * 65}")

    label = result.get("label", "unknown")
    confidence = result.get("confidence", 0.0)
    conflicting = result.get("conflicting_signals", False)
    has_table = result.get("has_table", False)
    signals_fired = result.get("signals_fired", 0)
    if "manual_review" in result:
        manual_review = result["manual_review"]
    else:
        print("[WARNING] manual_review missing from handwriting result; defaulting to True")
        manual_review = True
    review_reasons = result.get("review_reasons", [])

    print(f"Label             : {label}")
    print(f"Confidence        : {confidence}")
    print(f"Manual Review     : {manual_review}")
    print(f"Review Reasons    : {review_reasons}")
    print(f"Table Detected    : {has_table}")
    print(f"Signals Fired     : {signals_fired}")
    print(f"Conflicting Votes : {conflicting}")

    signal_votes = result.get("signal_votes", {})
    if not signal_votes:
        print("\n[INFO] No signal breakdown available")
        return

    print("\nSIGNAL BREAKDOWN:\n")
    for name, data in signal_votes.items():
        vote = data.get("vote", "unknown")
        value = data.get("value", 0)
        reliability = data.get("reliability", 1.0)
        print(f"{name:<24}Vote={vote:<12}Value={value:<10}Reliability={reliability}")
