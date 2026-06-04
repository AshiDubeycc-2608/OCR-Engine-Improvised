import cv2
import numpy as np
from PIL import Image, ImageOps

from root.handwriting_detector import detect_handwriting


IDEAL_MIN_WIDTH = 1600
ORIENTATION_SCORE_RATIO = 1.25
BLUR_THRESHOLD_LOW = 80
BLUR_THRESHOLD_HIGH = 300
NOISE_THRESHOLD_LOW = 4
NOISE_THRESHOLD_HIGH = 12
SHADOW_THRESHOLD = 35
LOW_CONTRAST_THRESHOLD = 35
SKEW_THRESHOLD = 1.5


# Apply EXIF orientation so camera photos display upright
def correct_exif_orientation(image):
    try:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        corrected = ImageOps.exif_transpose(pil_image)
        corrected_bgr = cv2.cvtColor(np.array(corrected), cv2.COLOR_RGB2BGR)
        if corrected_bgr.shape == image.shape and np.array_equal(corrected_bgr, image):
            print("[INFO] EXIF Orientation : No correction needed")
            return image, False

        print("[INFO] EXIF Orientation Corrected")
        return corrected_bgr, True
    except Exception as exc:
        print(f"[INFO] EXIF Orientation skipped : {exc}")
        return image, False


def _to_gray(image):
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _orientation_score(gray):
    """Higher variance in horizontal projection suggests upright text lines."""
    small = cv2.resize(gray, (min(800, gray.shape[1]), min(800, gray.shape[0])))
    edges = cv2.Canny(small, 50, 150)
    return float(np.var(np.sum(edges, axis=1)))


def rotate_image(image, angle):
    if angle == 0:
        return image
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rotation angle: {angle}")


def correct_orientation(image):
    """Detect and fix 90/180/270 degree orientation before other preprocessing."""
    gray = _to_gray(image)
    best_angle = 0
    best_score = _orientation_score(gray)

    for angle in (90, 180, 270):
        rotated = rotate_image(image, angle)
        score = _orientation_score(_to_gray(rotated))
        if score > best_score * ORIENTATION_SCORE_RATIO:
            best_score = score
            best_angle = angle

    if best_angle:
        print(f"[INFO] Orientation Corrected : {best_angle}°")
        return rotate_image(image, best_angle), best_angle

    print("[INFO] Orientation OK")
    return image, 0


# Resize image while preserving aspect ratio
def normalize_image_size(image):

    h,w = image.shape[:2]

    if w >= IDEAL_MIN_WIDTH:
        return image

    scale = IDEAL_MIN_WIDTH / w

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        image,
        (new_w,new_h),
        interpolation=cv2.INTER_LANCZOS4
    )

    print(f"[INFO] Image Rescaled : {w}x{h} -> {new_w}x{new_h}")

    return resized


# Convert image to grayscale
def convert_to_grayscale(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    print("[INFO] Converted To Grayscale")

    return gray


# Estimate image blur using variance of Laplacian
def estimate_blur(gray):

    blur_score = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    print(f"[INFO] Blur Score : {blur_score:.2f}")

    return float(blur_score)


# Estimate image noise level
def estimate_noise(gray):

    blur = cv2.GaussianBlur(
        gray,
        (5,5),
        0
    )

    noise_map = cv2.absdiff(
        gray,
        blur
    )

    noise_score = noise_map.std()

    print(f"[INFO] Noise Score : {noise_score:.2f}")

    return float(noise_score)


# Detect low contrast image
def detect_low_contrast(gray):

    contrast = gray.std()

    print(f"[INFO] Contrast : {contrast:.2f}")

    return contrast < LOW_CONTRAST_THRESHOLD


# Detect shadow and illumination variation
def detect_shadow(gray):

    background = cv2.GaussianBlur(
        gray,
        (101,101),
        0
    )

    diff = cv2.absdiff(
        gray,
        background
    )

    shadow_score = diff.mean()

    print(f"[INFO] Shadow Score : {shadow_score:.2f}")

    return shadow_score > SHADOW_THRESHOLD


# Detect skew angle using Hough transform
def detect_skew(gray):

    edges = cv2.Canny(
        gray,
        50,
        150
    )

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi/180,
        threshold=120,
        minLineLength=max(gray.shape)//4,
        maxLineGap=30
    )

    if lines is None:
        print("[INFO] No Skew Detected")
        return 0.0

    angles = []

    for line in lines:

        x1,y1,x2,y2 = line[0]

        angle = np.degrees(
            np.arctan2(
                y2-y1,
                x2-x1
            )
        )

        if -30 < angle < 30:
            angles.append(angle)

    if len(angles) == 0:
        return 0.0

    skew_angle = np.median(angles)

    print(f"[INFO] Skew Angle : {skew_angle:.2f}")

    return float(skew_angle)


# Remove shadows using illumination normalization
def remove_shadow(image):

    rgb_planes = cv2.split(image)

    result_planes = []

    for plane in rgb_planes:

        dilated = cv2.dilate(
            plane,
            np.ones((7,7),np.uint8)
        )

        background = cv2.medianBlur(
            dilated,
            21
        )

        diff = 255 - cv2.absdiff(
            plane,
            background
        )

        normalized = cv2.normalize(
            diff,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        result_planes.append(normalized)

    result = cv2.merge(result_planes)

    print("[INFO] Shadow Removed")

    return result


# Enhance image contrast using CLAHE
def enhance_contrast(gray):

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8,8)
    )

    enhanced = clahe.apply(gray)

    print("[INFO] Contrast Enhanced")

    return enhanced


# Remove image noise adaptively
def remove_noise(gray,noise_score):

    if noise_score < NOISE_THRESHOLD_LOW:

        print("[INFO] Noise Removal Skipped")

        return gray

    if noise_score < NOISE_THRESHOLD_HIGH:

        denoised = cv2.bilateralFilter(
            gray,
            5,
            50,
            50
        )

        print("[INFO] Bilateral Noise Removal Applied")

        return denoised

    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        8,
        7,
        21
    )

    print("[INFO] Strong Noise Removal Applied")

    return denoised


# Restore blurry text edges carefully without hallucinating edges
def sharpen_image(gray,blur_score):

    if blur_score > 85:

        print("[INFO] Sharpen skipped")

        return gray

    sigma = 1.5
    amount = 1.30

    if blur_score < 45:

        sigma = 1.5
        amount = 1.12

    gaussian = cv2.GaussianBlur(
        gray,
        (0,0),
        sigma
    )

    sharpened = cv2.addWeighted(
        gray,
        amount,
        gaussian,
        -(amount - 1.0),
        0
    )

    sharpened = np.clip(
        sharpened,
        0,
        255
    ).astype(np.uint8)

    print(
        f"[INFO] Sharpen applied "
        f"(sigma={sigma}, amount={amount})"
    )

    return sharpened


# Correct skewed document orientation
def deskew_image(gray,angle):

    if abs(angle) < SKEW_THRESHOLD:

        print("[INFO] Deskew Skipped")

        return gray

    h,w = gray.shape

    center = (w//2,h//2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    rotated = cv2.warpAffine(
        gray,
        matrix,
        (w,h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    print("[INFO] Deskew Applied")

    return rotated


# Binarize image using adaptive threshold
def adaptive_binarization(gray):

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    print("[INFO] Adaptive Threshold Applied")

    return binary


# Remove tiny noise components
def clean_morphology(binary):

    h,w = binary.shape

    kernel_size = max(1,w//1200)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_size,kernel_size)
    )

    cleaned = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    print(f"[INFO] Morphology Applied : Kernel={kernel_size}")

    return cleaned


# Measure edge preservation quality
def edge_preservation_score(original,processed):

    edge1 = cv2.Canny(
        original,
        100,
        200
    )

    edge2 = cv2.Canny(
        processed,
        100,
        200
    )

    score1 = np.count_nonzero(edge1)
    score2 = np.count_nonzero(edge2)

    ratio = score2 / (score1 + 1e-9)

    print(f"[INFO] Edge Preservation Ratio : {ratio:.3f}")

    return ratio


# Select best output between processed and original
def validate_output(original_gray,processed_gray):

    ratio = edge_preservation_score(
        original_gray,
        processed_gray
    )

    if ratio < 0.55:

        print("[INFO] Processed Image Rejected")

        return original_gray

    print("[INFO] Processed Image Accepted")

    return processed_gray


# Run complete adaptive industrial preprocessing pipeline
def preprocess_document(image):

    print("\n========== PREPROCESSING STARTED ==========\n")

    image, exif_corrected = correct_exif_orientation(image)
    image, orientation_angle = correct_orientation(image)
    image = normalize_image_size(image)

    gray_original = convert_to_grayscale(image)

    blur_score = estimate_blur(gray_original)

    noise_score = estimate_noise(gray_original)

    low_contrast = detect_low_contrast(gray_original)

    shadow_detected = detect_shadow(gray_original)

    skew_angle = detect_skew(gray_original)

    if shadow_detected:

        image = remove_shadow(image)

    gray = convert_to_grayscale(image)

    if low_contrast:

        gray = enhance_contrast(gray)

    gray = remove_noise(
        gray,
        noise_score
    )

    gray = sharpen_image(
        gray,
        blur_score
    )

    gray = deskew_image(
        gray,
        skew_angle
    )

    binary = adaptive_binarization(gray)

    cleaned = clean_morphology(binary)

    final_output = validate_output(
        gray_original,
        cleaned
    )

    print("\n========== PREPROCESSING FINISHED ==========\n")

    return {

        "original_gray":
            gray_original,

        "enhanced_gray":
            gray,

        "binary":
            binary,

        "processed":
            cleaned,

        "final":
            final_output,

        "metrics": {

            "blur_score":
                blur_score,

            "noise_score":
                noise_score,

            "low_contrast":
                low_contrast,

            "shadow_detected":
                shadow_detected,

            "skew_angle":
                skew_angle,

            "orientation_corrected":
                exif_corrected or bool(orientation_angle),

            "orientation_angle":
                orientation_angle,
        }
    }


def _build_page_analysis(image, preprocessing, handwriting):

    original_gray = preprocessing["original_gray"]
    metrics = preprocessing["metrics"]

    return {
        "width":
            int(image.shape[1]),

        "height":
            int(image.shape[0]),

        "blur_score":
            metrics["blur_score"],

        "brightness":
            float(np.mean(original_gray)),

        "contrast":
            float(np.std(original_gray)),

        "noise_level":
            metrics["noise_score"],

        "skew_angle":
            metrics["skew_angle"],

        "has_shadow":
            metrics["shadow_detected"],

        "shadow_detected":
            metrics["shadow_detected"],

        "low_contrast":
            metrics["low_contrast"],

        "has_table":
            False,

        "is_blurry":
            metrics["blur_score"] < BLUR_THRESHOLD_LOW,

        "is_dark":
            float(np.mean(original_gray)) < 80,

        "is_skewed":
            abs(metrics["skew_angle"]) >= SKEW_THRESHOLD,

        "is_low_res":
            image.shape[1] < IDEAL_MIN_WIDTH,

        "is_handwritten":
            handwriting.get("label") == "handwritten",

        "handwriting_label":
            handwriting.get("label"),

        "handwriting_conf":
            handwriting.get("confidence"),

        "stroke_variance":
            handwriting.get("signal_votes", {})
            .get("stroke_width", {})
            .get("value"),

        "hw_manual_review":
            handwriting.get("manual_review", False),
    }


def run_preprocessing(loaded):

    if not isinstance(loaded, dict) or "images" not in loaded:
        raise ValueError(
            "Loaded data must be a dict containing an 'images' key"
        )

    pages = []
    metadata = loaded.get("metadata", {})
    source_type = metadata.get("file_type", "unknown")

    for idx, image in enumerate(loaded["images"], start=1):

        preprocessing = preprocess_document(image)

        handwriting = detect_handwriting(
            preprocessing["enhanced_gray"]
        )

        pages.append({
            "page_num":
                idx,

            "analysis":
                _build_page_analysis(
                    image,
                    preprocessing,
                    handwriting
                ),

            "steps_done": [
                "exif_orientation",
                "correct_orientation",
                "normalize_image_size",
                "grayscale_conversion",
                "blur_estimation",
                "noise_estimation",
                "shadow_detection",
                "contrast_enhancement",
                "noise_removal",
                "sharpen",
                "deskew",
                "adaptive_binarization",
                "clean_morphology",
                "validate_output",
            ],

            "source_type":
                source_type,

            "decision": {
                "ocr_selected":
                    None,
                "ocr_selection_source":
                    "preprocessing_only",
                "ssim_score":
                    None,
                "edge_ratio":
                    None,
                "decision_reasons": [
                    "OCR not requested for this run"
                ],
            },

            "handwriting":
                handwriting,

            "preprocessing":
                preprocessing,
        })

    return {
        "pages":
            pages,

        "page_count":
            len(pages),

        "metadata":
            metadata,

        "pdf_intelligence":
            loaded.get("pdf_intelligence"),
    }

if __name__ == "__main__":

    image_path = "test.jpg"

    image = cv2.imread(image_path)

    if image is None:

        print("[ERROR] Failed To Load Image")

        exit()

    result = preprocess_document(image)

    cv2.imshow(
        "Original",
        result["original_gray"]
    )

    cv2.imshow(
        "Processed",
        result["final"]
    )

    cv2.waitKey(0)

    cv2.destroyAllWindows()
