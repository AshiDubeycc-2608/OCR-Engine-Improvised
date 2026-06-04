"""CLI entry point for the industrial OCR pipeline."""

import sys

from root.pipeline import run_pipeline


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("python3 main.py <file_path>")
        print("python3 main.py <file_path> --no-save")
        print("python3 main.py <file_path> --ground-truth <gt.json>\n")
        sys.exit(0)

    args = sys.argv[1:]
    file_path = args[0]
    save_output = "--no-save" not in args
    ground_truth_path = None
    if "--ground-truth" in args:
        gt_index = args.index("--ground-truth")
        if gt_index + 1 >= len(args):
            print("\n[ERROR] --ground-truth requires a JSON file path.\n")
            sys.exit(1)
        ground_truth_path = args[gt_index + 1]

    run_pipeline(
        file_path,
        save_output=save_output,
        ground_truth_path=ground_truth_path,
    )
