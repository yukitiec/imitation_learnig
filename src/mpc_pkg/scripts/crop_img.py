"""
# Check the size of image
python ~/imitation_ws/src/mpc_pkg/scripts/crop_img.py \
    --input ~/imitation_ws/src/mpc_pkg/mpc_pkg/ibvs/template/cropped/ball \
    --mode check

# Interaction cropping
python ~/imitation_ws/src/mpc_pkg/scripts/crop_img.py \
    --input ~/imitation_ws/src/mpc_pkg/mpc_pkg/ibvs/template/tmp \
    --output ~/imitation_ws/src/mpc_pkg/mpc_pkg/ibvs/template/cropped/ball \
    --width 30 \
    --height 30 \
    --mode crop
"""
import argparse
from pathlib import Path

import cv2


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def check_image_size(input_dir):
    """Display image dimensions and aspect ratios."""

    input_dir = Path(input_dir)

    for image_path in sorted(input_dir.iterdir()):
        if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Failed to read: {image_path.name}")
            continue

        height, width = image.shape[:2]

        print(
            f"{image_path.name}: "
            f"{width} x {height} "
            f"(Aspect ratio: {width / height:.3f})"
        )


def interactive_crop(image, window_name="Select ROI"):
    """Interactively select a cropping region using the mouse."""

    roi = cv2.selectROI(
        window_name,
        image,
        showCrosshair=True,
        fromCenter=False,
    )

    cv2.destroyWindow(window_name)

    x, y, width, height = map(int, roi)

    if width == 0 or height == 0:
        print("Cropping canceled.")
        return None

    cropped_image = image[
        y:y + height,
        x:x + width,
    ]

    return cropped_image


def process_images(
    input_dir,
    output_dir,
    target_width,
    target_height,
):
    """Interactively crop and resize images."""

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path for path in input_dir.iterdir()
        if path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for image_path in image_paths:

        print(f"\nProcessing: {image_path.name}")

        image = cv2.imread(str(image_path))

        if image is None:
            print("Failed to load image. Skipping.")
            continue

        original_height, original_width = image.shape[:2]

        print(
            f"Original size: "
            f"{original_width} x {original_height}"
        )

        # Interactive ROI selection
        print("Select ROI and press ENTER or SPACE to confirm.")
        print("Press C or ESC to cancel.")

        cropped_image = interactive_crop(
            image,
            window_name=image_path.name,
        )

        if cropped_image is None:
            continue

        # Resize cropped image
        resized_image = cv2.resize(
            cropped_image,
            (target_width, target_height),
            interpolation=cv2.INTER_LANCZOS4,
        )

        # Save image
        output_path = output_dir / image_path.name

        success = cv2.imwrite(
            str(output_path),
            resized_image,
        )

        if success:
            print(
                f"Saved: {output_path} "
                f"({target_width} x {target_height})"
            )
        else:
            print(f"Failed to save: {output_path}")

    cv2.destroyAllWindows()


def main():

    parser = argparse.ArgumentParser(
        description="Check, interactively crop, and resize images."
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input image directory",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="./output",
        help="Output image directory",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=1920,
        help="Target image width",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="Target image height",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["check", "crop"],
        default="check",
        help="Operation mode",
    )

    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0:
        parser.error("Target width and height must be positive.")

    if args.mode == "check":

        check_image_size(args.input)

    elif args.mode == "crop":

        process_images(
            args.input,
            args.output,
            args.width,
            args.height,
        )


if __name__ == "__main__":
    main()