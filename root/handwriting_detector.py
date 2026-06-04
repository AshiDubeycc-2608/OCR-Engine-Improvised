import cv2
import numpy as np


UNCERTAIN_THRESHOLD = 0.48
MANUAL_REVIEW_CONFIDENCE = 0.52

MIN_CONTENT_PIXELS = 500
MIN_WIDTH = 200
MIN_HEIGHT = 150

SW_PRINTED_MAX = 0.18
SW_HANDWRITTEN_MIN = 0.32

CURV_PRINTED_MAX = 0.18
CURV_HW_MIN = 0.42

SLANT_PRINTED_MAX = 5.0
SLANT_HW_MIN = 14.0

SOLIDITY_PRINTED_MIN = 0.84
SOLIDITY_HW_MAX = 0.72

RUNLEN_PRINTED_MAX = 0.38
RUNLEN_HW_MIN = 1.45

LOOP_PRINTED_MIN = 0.35
LOOP_HW_MAX = 0.03


SIGNAL_WEIGHTS = {
    "stroke_width": 3.5,
    "contour_irregularity": 3.0,
    "curvature_variance": 2.8,
    "slant_variation": 2.5,
    "component_entropy": 2.2,
    "run_length": 1.0,
    "loop_ratio": 0.6,
    "edge_straightness": 0.5,
    "baseline_regularity": 0.4,
    "spatial_consistency": 0.1,
}


def _normalise_resolution(gray):

    h, w = gray.shape

    target = 1400

    if w >= target:
        return gray

    scale = target / w

    return cv2.resize(
        gray,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_LANCZOS4
    )

# Estimate image blur using Laplacian variance
def _estimate_blur(gray):

    score = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    return float(score)


# Estimate local noise level
def _estimate_noise(gray):

    blur = cv2.GaussianBlur(
        gray,
        (5,5),
        0
    )

    diff = cv2.absdiff(
        gray,
        blur
    )

    return float(diff.std())


# Detect low contrast image
def _is_low_contrast(gray):

    return gray.std() < 35

def _clean_binary(gray):

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )

    eq = clahe.apply(gray)

    blur = cv2.bilateralFilter(
        eq,
        5,
        50,
        50
    )

    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2, 2)
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    return binary


def _remove_table_lines(gray):

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12
    )

    h_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (40, 1)
    )

    v_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, 40)
    )

    h_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        h_kernel
    )

    v_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        v_kernel
    )

    lines = cv2.bitwise_or(
        h_lines,
        v_lines
    )

    lines = cv2.dilate(
        lines,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    cleaned = cv2.inpaint(
        binary,
        lines,
        3,
        cv2.INPAINT_TELEA
    )

    return cleaned


def _has_content(binary):

    return int(
        cv2.countNonZero(binary)
    ) >= MIN_CONTENT_PIXELS


def _signal_stroke_width(binary):

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    stroke_vars = []

    for i in range(1, num_labels):

        x, y, w, h, area = stats[i]

        if area < 20 or area > 4000:
            continue

        comp = binary[
            y:y+h,
            x:x+w
        ]

        if comp.size == 0:
            continue

        dist = cv2.distanceTransform(
            comp,
            cv2.DIST_L2,
            5
        )

        vals = dist[dist > 1.0]

        if len(vals) < 15:
            continue

        vals = vals.astype(np.float32)

        mean_sw = float(np.mean(vals))

        if (
            np.isnan(mean_sw) or
            np.isinf(mean_sw) or
            mean_sw < 1e-4
        ):
            continue

        std_sw = float(np.std(vals))

        if (
            np.isnan(std_sw) or
            np.isinf(std_sw)
        ):
            continue

        ratio = std_sw / (mean_sw + 1e-6)

        if (
            np.isnan(ratio) or
            np.isinf(ratio)
        ):
            continue

        stroke_vars.append(ratio)

    if len(stroke_vars) < 8:
        return 0, 0.0, 0.0

    stroke_vars = np.array(
        stroke_vars,
        dtype=np.float32
    )

    stroke_vars = stroke_vars[
        np.isfinite(stroke_vars)
    ]

    if len(stroke_vars) == 0:
        return 0, 0.0, 0.0

    cv_sw = float(
        np.median(stroke_vars)
    )

    spread = float(
        np.std(stroke_vars)
    )

    if cv_sw < SW_PRINTED_MAX:
        vote = -1

    elif cv_sw > SW_HANDWRITTEN_MIN:
        vote = 1

    else:
        vote = 0

    return (
        vote,
        round(cv_sw, 4),
        round(spread, 4)
    )


# Measure straight-line dominance for printed-text estimation
def _signal_edge_straightness(gray):

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    total_edge = max(
        int(cv2.countNonZero(edges)),
        1
    )

    h,w = gray.shape

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=60,
        minLineLength=max(w // 8,40),
        maxLineGap=12
    )

    if lines is None:

        return (
            0,
            0.0,
            {
                "reason":"no_lines"
            }
        )

    line_mask = np.zeros_like(edges)

    valid_lengths = []

    horizontal_count = 0

    for l in lines:

        x1,y1,x2,y2 = l[0]

        dx = x2 - x1
        dy = y2 - y1

        length = np.hypot(dx,dy)

        if length < 25:
            continue

        angle = abs(
            np.degrees(
                np.arctan2(dy,dx)
            )
        )

        if angle < 12 or angle > 168:

            horizontal_count += 1

            valid_lengths.append(length)

            cv2.line(
                line_mask,
                (x1,y1),
                (x2,y2),
                255,
                2
            )

    if len(valid_lengths) < 10:

        return (
            0,
            0.0,
            {
                "reason":"insufficient_lines"
            }
        )

    valid_lengths = np.array(
        valid_lengths,
        dtype=np.float32
    )

    valid_lengths = valid_lengths[
        valid_lengths <
        np.percentile(valid_lengths,95)
    ]

    straight_ratio = (
        cv2.countNonZero(line_mask) /
        total_edge
    )

    avg_length = float(
        np.mean(valid_lengths)
    )

    if straight_ratio > 0.34 and avg_length > 60:

        vote = -1

    elif straight_ratio < 0.08:

        vote = 1

    else:

        vote = 0

    print(
        f"[INFO] Edge Straightness : "
        f"{straight_ratio:.4f}"
    )

    return (
        vote,
        round(straight_ratio,4),
        {
            "avg_length":
                round(avg_length,2),

            "horizontal_lines":
                horizontal_count
        }
    )


def _signal_contour_irregularity(binary):

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    h, w = binary.shape

    min_area = (w * h) * 0.00005
    max_area = (w * h) * 0.02

    solidities = []

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area < min_area or area > max_area:
            continue

        hull = cv2.convexHull(cnt)

        hull_a = cv2.contourArea(hull)

        if hull_a < 1:
            continue

        solidities.append(area / hull_a)

    if len(solidities) < 10:
        return 0, 0.0, 0.0

    mean_sol = float(
        np.mean(solidities)
    )

    if mean_sol > SOLIDITY_PRINTED_MIN:
        vote = -1

    elif mean_sol < SOLIDITY_HW_MAX:
        vote = 1

    else:
        vote = 0

    return (
        vote,
        round(mean_sol, 4),
        round(float(np.std(solidities)), 4)
    )


def _signal_curvature_variance(binary):

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    curvatures = []

    for cnt in contours:

        if len(cnt) < 20:
            continue

        pts = cnt[:, 0, :]

        dx = np.gradient(
            pts[:, 0].astype(np.float32)
        )

        dy = np.gradient(
            pts[:, 1].astype(np.float32)
        )

        ddx = np.gradient(dx)
        ddy = np.gradient(dy)

        denom = (
            (dx * dx + dy * dy) ** 1.5
        ) + 1e-6

        curvature = np.abs(
            dx * ddy - dy * ddx
        ) / denom

        if len(curvature) > 5:

            curvatures.append(
                np.std(curvature)
            )

    if len(curvatures) < 10:
        return 0, 0.0, 0.0

    mean_curv = float(
        np.mean(curvatures)
    )

    if mean_curv > CURV_HW_MIN:
        vote = 1

    elif mean_curv < CURV_PRINTED_MAX:
        vote = -1

    else:
        vote = 0

    return (
        vote,
        round(mean_curv, 4),
        round(float(np.std(curvatures)), 4)
    )


def _signal_slant_variation(binary):

    lines = cv2.HoughLinesP(
        binary,
        1,
        np.pi / 180,
        threshold=20,
        minLineLength=15,
        maxLineGap=5
    )

    if lines is None:
        return 0, 0.0, 0.0

    angles = []

    for l in lines:

        x1, y1, x2, y2 = l[0]

        if x2 == x1:
            continue

        angle = np.degrees(
            np.arctan2(
                y2 - y1,
                x2 - x1
            )
        )

        if -45 < angle < 45:
            angles.append(angle)

    if len(angles) < 20:
        return 0, 0.0, 0.0

    spread = float(np.std(angles))

    if spread > SLANT_HW_MIN:
        vote = 1

    else:
        vote = 0

    return vote, round(spread, 4), 0.0


# Measure connected-component entropy stability
def _signal_component_entropy(binary):

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    areas = []

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area > 5:

            areas.append(area)

    if len(areas) < 20:

        return (
            0,
            0.0,
            {
                "reason":"insufficient_components"
            }
        )

    hist, _ = np.histogram(
        areas,
        bins=20
    )

    hist = hist[
        hist > 0
    ]

    if len(hist) == 0:

        return (
            0,
            0.0,
            {
                "reason":"empty_histogram"
            }
        )

    probabilities = (
        hist.astype(np.float32) /
        max(float(np.sum(hist)), 1.0)
    )

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    entropy = float(entropy)

    areas = np.array(
        areas,
        dtype=np.float32
    )

    area_mean = float(
        np.mean(areas)
    )

    area_std = float(
        np.std(areas)
    )

    area_cv = area_std / max(area_mean, 1e-6)

    if entropy < 0.01 and area_cv < 1.5:

        print(
            "[INFO] Entropy unstable -> abstaining"
        )

        return (
            0,
            entropy,
            {
                "reason":"unstable_entropy"
            }
        )

    if area_cv > 2.5:

        vote = 1

    elif area_cv < 1.5:

        vote = -1

    else:

        vote = 0

    print(
        f"[INFO] Component Entropy : "
        f"{entropy:.4f}"
    )

    return (
        vote,
        round(entropy,4),
        {
            "area_cv":
                round(area_cv,4),

            "component_count":
                int(len(areas))
        }
    )


def _signal_spatial_consistency(binary):

    h, w = binary.shape

    rows = cols = 6

    ch, cw = h // rows, w // cols

    cell_vars = []

    for r in range(rows):

        for c in range(cols):

            cell = binary[
                r*ch:(r+1)*ch,
                c*cw:(c+1)*cw
            ]

            if cv2.countNonZero(cell) < 30:
                continue

            dist = cv2.distanceTransform(
                cell,
                cv2.DIST_L2,
                3
            )

            vals = dist[dist > 0.5]

            if len(vals) < 20:
                continue

            cell_vars.append(
                float(np.std(vals))
            )

    if len(cell_vars) < 4:
        return 0, 0.0, 0.0

    spread = float(
        np.std(cell_vars)
    )

    if spread > 1.5:
        vote = 1

    else:
        vote = 0

    return (
        vote,
        round(spread, 4),
        round(float(np.mean(cell_vars)), 4)
    )


def _signal_baseline_regularity(binary):

    projection = np.sum(
        binary,
        axis=1
    ).astype(float)

    threshold = projection.max() * 0.25

    in_line = projection > threshold

    transitions = np.diff(
        in_line.astype(int)
    )

    starts = np.where(
        transitions == 1
    )[0]

    if len(starts) < 3:
        return 0, 0.0, 0.0

    gaps = np.diff(starts).astype(float)

    cv_gaps = (
        float(np.std(gaps)) /
        max(float(np.mean(gaps)), 1.0)
    )

    if cv_gaps > 0.45:
        vote = 1

    elif cv_gaps < 0.25:
        vote = -1

    else:
        vote = 0

    return (
        vote,
        round(cv_gaps, 4),
        round(float(np.mean(gaps)), 4)
    )


# Measure texture irregularity using robust run-length statistics
def _signal_run_length(binary):

    sampled = binary[::4, :]

    all_runs = []

    for row in sampled:

        padded = np.concatenate([
            [0],
            (row > 0).astype(np.int8),
            [0]
        ])

        diff = np.diff(padded)

        starts = np.where(diff == 1)[0]

        ends = np.where(diff == -1)[0]

        run_lens = ends - starts

        valid_runs = run_lens[
            run_lens > 1
        ]

        if len(valid_runs) > 0:

            all_runs.append(valid_runs)

    if len(all_runs) == 0:

        return (
            0,
            0.0,
            {
                "reason":"no_runs"
            }
        )

    runs = np.concatenate(all_runs)

    if len(runs) < 30:

        return (
            0,
            0.0,
            {
                "reason":"insufficient_runs"
            }
        )

    runs = runs.astype(np.float32)

    # Remove extreme outliers
    p95 = np.percentile(
        runs,
        95
    )

    runs = runs[
        runs <= p95
    ]

    if len(runs) < 20:

        return (
            0,
            0.0,
            {
                "reason":"unstable_distribution"
            }
        )

    mean_run = float(
        np.mean(runs)
    )

    std_run = float(
        np.std(runs)
    )

    if mean_run < 1e-5:

        return (
            0,
            0.0,
            {
                "reason":"invalid_mean"
            }
        )

    cv_runs = std_run / mean_run

    # Stability suppression
    if cv_runs > 4.0:

        return (
            0,
            round(cv_runs,4),
            {
                "reason":"extreme_variation"
            }
        )

    if cv_runs > RUNLEN_HW_MIN:

        vote = 1

    elif cv_runs < RUNLEN_PRINTED_MAX:

        vote = -1

    else:

        vote = 0

    print(
        f"[INFO] Run-Length CV : "
        f"{cv_runs:.4f}"
    )

    return (

        vote,

        round(cv_runs,4),

        {
            "mean_run":
                round(mean_run,4),

            "std_run":
                round(std_run,4),

            "run_count":
                int(len(runs))
        }
    )



def _signal_loop_ratio(binary):

    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None or len(contours) < 5:
        return 0, 0.0, 0.0

    h_arr = hierarchy[0]

    inner_count = int(
        np.sum(h_arr[:, 3] >= 0)
    )

    outer_count = int(
        np.sum(h_arr[:, 3] < 0)
    )

    total = max(outer_count, 1)

    loop_ratio = inner_count / total

    if loop_ratio < LOOP_HW_MAX:
        vote = 1

    elif loop_ratio > LOOP_PRINTED_MIN:
        vote = -1

    else:
        vote = 0

    return vote, round(loop_ratio, 4), 0.0


# Aggregate votes using agreement-aware confidence scoring
def _aggregate_votes(
    votes,
    reliability,
    has_table
):

    weighted_sum = 0.0
    total_weight = 0.0

    positive_weight = 0.0
    negative_weight = 0.0

    active = 0

    ignore_signals = set()

    if has_table:

        ignore_signals = {
            "edge_straightness",
            "spatial_consistency",
            "slant_variation"
        }

    for name,(vote,val,aux) in votes.items():

        if name in ignore_signals:
            continue

        if vote == 0:
            continue

        reliability_factor = reliability.get(
            name,
            1.0
        )

        weight = (
            SIGNAL_WEIGHTS[name] *
            reliability_factor
        )

        weighted_sum += (
            vote * weight
        )

        total_weight += weight

        active += 1

        if vote > 0:

            positive_weight += weight

        else:

            negative_weight += weight

    if total_weight == 0:

        return {

            "is_handwritten":False,

            "confidence":0.0,

            "label":"uncertain",

            "signals_fired":0,

            "conflicting_signals":False
        }

    score = weighted_sum / total_weight

    dominant = max(
        positive_weight,
        negative_weight
    )

    agreement_ratio = dominant / max(
        total_weight,
        1e-6
    )

    balance_ratio = abs(
        positive_weight - negative_weight
    ) / max(
        total_weight,
        1e-6
    )

    opposing_ratio = min(
        positive_weight,
        negative_weight
    ) / max(
        total_weight,
        1e-6
    )

    confidence = (
        0.55 * abs(score) +
        0.30 * agreement_ratio +
        0.15 * balance_ratio
    )

    confidence *= (
        0.82 +
        (
            active /
            max(len(votes),1)
        ) * 0.18
    )

    confidence = min(
        1.0,
        confidence
    )

    conflicting_signals = (
        positive_weight > 0 and
        negative_weight > 0 and
        agreement_ratio < 0.72
    )

    is_hw = score > 0

    if confidence < UNCERTAIN_THRESHOLD:

        label = "uncertain"

    elif is_hw:

        label = "handwritten"

    else:

        label = "printed"

    print(
        f"[INFO] Weighted Score : "
        f"{score:.4f}"
    )

    print(
        f"[INFO] Agreement Ratio : "
        f"{agreement_ratio:.4f}"
    )

    print(
        f"[INFO] Confidence : "
        f"{confidence:.4f}"
    )

    print(
        f"[INFO] Conflicting Signals : "
        f"{conflicting_signals}"
    )

    return {

        "is_handwritten":
            is_hw,

        "confidence":
            round(confidence,4),

        "label":
            label,

        "signals_fired":
            active,

        "conflicting_signals":
            conflicting_signals
    }

# Build adaptive signal reliability map
def _build_reliability_map(
    blur_score,
    noise_score,
    low_contrast
):

    contour_factor = 1.0

    if blur_score < 180:

        contour_factor *= 0.85

    if blur_score < 90:

        contour_factor *= 0.75

    if noise_score > 10:

        contour_factor *= 0.85

    if low_contrast:

        contour_factor *= 0.85

    contour_factor = max(
        contour_factor,
        0.55
    )

    reliability = {

        "stroke_width":1.0,

        "contour_irregularity":
            contour_factor,

        "curvature_variance":
            contour_factor,

        "slant_variation":
            0.95,

        "component_entropy":
            0.85,

        "run_length":
            0.92,

        "loop_ratio":
            0.82,

        "edge_straightness":
            0.80,

        "baseline_regularity":
            0.88,

        "spatial_consistency":
            0.75
    }

    print(
        f"[INFO] Contour Reliability : "
        f"{contour_factor:.3f}"
    )

    return reliability


def detect_handwriting(image):

    if len(image.shape) == 2:

        gray = image

        h, w = image.shape

    else:

        h, w = image.shape[:2]

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    if w < MIN_WIDTH or h < MIN_HEIGHT:

        return {
            "is_handwritten": False,
            "confidence": 0.0,
            "label": "uncertain",
            "stroke_variance": 0.0,
            "signal_votes": {},
            "signals_fired": 0,
            "manual_review": True,
            "error": "image_too_small"
        }

    gray = _normalise_resolution(gray)

    blur_score = _estimate_blur(gray)

    noise_score = _estimate_noise(gray)

    low_contrast = _is_low_contrast(gray)

    print(
        f"[INFO] Blur Score : "
        f"{blur_score:.2f}"
    )

    print(
        f"[INFO] Noise Score : "
        f"{noise_score:.2f}"
    )

    print(
        f"[INFO] Low Contrast : "
        f"{low_contrast}"
    )

    table_edges = cv2.Canny(
        gray,
        50,
        150
    )

    h_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (45, 1)
    )

    v_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, 45)
    )

    h_lines = cv2.morphologyEx(
        table_edges,
        cv2.MORPH_OPEN,
        h_kernel
    )

    v_lines = cv2.morphologyEx(
        table_edges,
        cv2.MORPH_OPEN,
        v_kernel
    )

    intersections = cv2.bitwise_and(
        h_lines,
        v_lines
    )

    has_table = bool(
        cv2.countNonZero(h_lines) > 120 and
        cv2.countNonZero(v_lines) > 120 and
        cv2.countNonZero(intersections) > 25
    )

    if has_table:

        print(
            "[INFO] Table-aware mode enabled"
        )

        binary = _remove_table_lines(gray)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2,2)
        )

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel
        )

    else:

        binary = _clean_binary(gray)

    if not _has_content(binary):

        return {
            "is_handwritten": False,
            "confidence": 0.0,
            "label": "uncertain",
            "stroke_variance": 0.0,
            "signal_votes": {},
            "signals_fired": 0,
            "manual_review": True,
            "error": "insufficient_content"
        }
    
    reliability = _build_reliability_map(
    blur_score,
    noise_score,
    low_contrast
    )

    votes = {
        "stroke_width": _signal_stroke_width(binary),
        "contour_irregularity": _signal_contour_irregularity(binary),
        "curvature_variance": _signal_curvature_variance(binary),
        "slant_variation": _signal_slant_variation(binary),
        "component_entropy": _signal_component_entropy(binary),
        "run_length": _signal_run_length(binary),
        "loop_ratio": _signal_loop_ratio(binary),
        "edge_straightness": _signal_edge_straightness(gray),
        "baseline_regularity": _signal_baseline_regularity(binary),
        "spatial_consistency": _signal_spatial_consistency(binary),
    }

    decision = _aggregate_votes(
        votes,
        reliability,
        has_table
    )

    review_reasons = []

    if decision["confidence"] < MANUAL_REVIEW_CONFIDENCE:
        review_reasons.append("low_confidence")

    if decision["label"] == "uncertain":
        review_reasons.append("uncertain_label")

    if decision["signals_fired"] < 2:
        review_reasons.append("too_few_signals")

    manual_review = bool(review_reasons)

    vote_labels = {
        -1: "printed",
        0: "abstain",
        1: "handwritten"
    }

    signal_report = {

        name: {

            "vote":
                vote_labels[v[0]],

            "value":
                v[1],

            "aux":
                v[2],

            "weight":
                SIGNAL_WEIGHTS[name],

            "reliability":
                reliability.get(name,1.0)

        }

        for name,v in votes.items()
    }

    return {

        "is_handwritten":
            decision["is_handwritten"],

        "confidence":
            decision["confidence"],

        "label":
            decision["label"],

        "conflicting_signals":
            decision["conflicting_signals"],

        "manual_review":
            manual_review,

        "review_reasons":
            review_reasons,

        "has_table":
            has_table,

        "signal_votes":
            signal_report,

        "signals_fired":
            decision["signals_fired"]
    }
