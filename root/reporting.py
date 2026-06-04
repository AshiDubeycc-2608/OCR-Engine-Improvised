"""Console reporting helpers for OCR pipeline output."""


def print_quality_analysis(metrics, page_num):
    print(f"\n{'=' * 65}")
    print(f"PAGE {page_num} - QUALITY ANALYSIS")
    print(f"{'=' * 65}")
    print(f"Blur Score            : {metrics['blur_score']}")
    print(f"Noise Score           : {metrics['noise_score']}")
    print(f"Low Contrast          : {metrics['low_contrast']}")
    print(f"Shadow Detected       : {metrics['shadow_detected']}")
    print(f"Skew Angle            : {metrics['skew_angle']}")
    print(f"Orientation Corrected : {metrics.get('orientation_corrected', False)}")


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
