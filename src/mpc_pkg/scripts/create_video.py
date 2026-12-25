import cv2
from pathlib import Path


def create_video(
    image_dir: str,
    output_path: str = "output.mp4",
    fps: int = 30,
    image_extensions: tuple = (".png", ".jpg", ".jpeg", ".bmp", ".tiff"),
):
    """
    Create a video from images in a directory.

    Args:
        image_dir: Path to the directory containing images.
        output_path: Path to the output video.
        fps: Frames per second.
        image_extensions: Supported image extensions.
    """

    image_dir = Path(image_dir)

    # Get and sort image paths
    image_paths = sorted(
        [
            p for p in image_dir.iterdir()
            if p.suffix.lower() in image_extensions
        ]
    )

    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")

    # Read the first image to determine video resolution
    first_image = cv2.imread(str(image_paths[0]))

    if first_image is None:
        raise ValueError(f"Failed to read {image_paths[0]}")

    height, width = first_image.shape[:2]

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(f"Failed to initialize video writer: {output_path}")

    try:
        for image_path in image_paths:
            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Warning: Skipping {image_path}")
                continue

            # Resize images to match the first image's resolution
            if image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height))

            writer.write(image)

            print(f"Processing: {image_path.name}")

    finally:
        writer.release()

    print(f"Video saved to: {output_path}")


if __name__ == "__main__":
    create_video(
        image_dir="/mnt/toshiba/yuki/imitation_ws/datasets/raw/episode_000103/images/image1",
        output_path="103_cam1.mp4",
        fps=30,
    )