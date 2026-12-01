"""
Stereo Vision demonstration using OpenCV StereoBM.

Example:
    python stereo_vision.py --left left.png --right right.png
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Stereo vision and disparity map")
    parser.add_argument("--left", required=True, help="Left camera image")
    parser.add_argument("--right", required=True, help="Right camera image")
    parser.add_argument("--output", default="stereo_output", help="Output folder")
    parser.add_argument("--num-disparities", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=15)
    args = parser.parse_args()

    left = cv2.imread(args.left)
    right = cv2.imread(args.right)

    if left is None:
        raise FileNotFoundError(f"Cannot read left image: {args.left}")
    if right is None:
        raise FileNotFoundError(f"Cannot read right image: {args.right}")

    if left.shape[:2] != right.shape[:2]:
        right = cv2.resize(right, (left.shape[1], left.shape[0]))

    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    # StereoBM requires numDisparities to be a positive multiple of 16
    # and blockSize to be an odd number greater than or equal to 5.
    num_disparities = max(16, (args.num_disparities // 16) * 16)
    block_size = max(5, args.block_size)
    if block_size % 2 == 0:
        block_size += 1

    stereo = cv2.StereoBM_create(
        numDisparities=num_disparities,
        blockSize=block_size
    )
    disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0

    # Normalize disparity for display and saving.
    valid = disparity > 0
    display = np.zeros(disparity.shape, dtype=np.uint8)
    if np.any(valid):
        values = disparity[valid]
        lo, hi = np.percentile(values, [2, 98])
        if hi > lo:
            display[valid] = np.clip((disparity[valid] - lo) * 255 / (hi - lo), 0, 255)

    disparity_color = cv2.applyColorMap(display, cv2.COLORMAP_JET)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "left_image.png"), left)
    cv2.imwrite(str(output_dir / "right_image.png"), right)
    cv2.imwrite(str(output_dir / "disparity_map.png"), disparity_color)

    combined = np.hstack((left, right, disparity_color))
    cv2.imwrite(str(output_dir / "stereo_result.png"), combined)

    cv2.imshow("Left Image", left)
    cv2.imshow("Right Image", right)
    cv2.imshow("Disparity Map", disparity_color)
    print("Results saved in:", output_dir.resolve())
    print("Press any key in an image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
