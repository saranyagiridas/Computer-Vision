
import csv
import random
import shutil
import zipfile
import requests
from pathlib import Path

DATASET_ID = "n66hhk695h"
VERSION = 1

BASE_DIR = Path(__file__).resolve().parent
DOWNLOAD_DIR = BASE_DIR / "downloads"
EXTRACT_DIR = DOWNLOAD_DIR / "jester_alternative"
OUTPUT_DIR = BASE_DIR / "dataset"

ZIP_URL = (
    f"https://api.data.mendeley.com/datasets/"
    f"{DATASET_ID}/zip?version={VERSION}"
)

random.seed(42)


def download_dataset():

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DOWNLOAD_DIR / "hand_gesture_dataset.zip"

    if zip_path.exists():
        print("Dataset archive already downloaded.")
        return zip_path

    print("Requesting dataset download from Mendeley...")

    response = requests.get(ZIP_URL, timeout=60)
    response.raise_for_status()

    data = response.json()
    download_url = data.get("url")

    if not download_url:
        raise RuntimeError(
            "Mendeley did not provide a download URL. "
            "Please download the ZIP manually from:\n"
            "https://data.mendeley.com/datasets/"
            "n66hhk695h/1"
        )

    print("Downloading dataset...")

    with requests.get(
        download_url,
        stream=True,
        timeout=(30, 300)
    ) as r:

        r.raise_for_status()

        total = int(r.headers.get("content-length", 0))
        downloaded = 0

        with open(zip_path, "wb") as file:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    downloaded += len(chunk)

                    if total:
                        percent = downloaded * 100 / total
                        print(
                            f"\rDownload: {percent:.1f}%",
                            end=""
                        )

    print("\nDownload completed.")
    return zip_path


def extract_dataset(zip_path):

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    marker = EXTRACT_DIR / ".extracted"

    if marker.exists():
        print("Dataset already extracted.")
        return

    print("Extracting dataset...")

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(EXTRACT_DIR)

    marker.touch()
    print("Extraction completed.")


def find_video_files():

    videos = []

    for video in EXTRACT_DIR.rglob("*.mp4"):

        # Prefer hand-only videos where available
        if "hand_only" in str(video).lower():
            videos.append(video)

    if not videos:
        videos = list(EXTRACT_DIR.rglob("*.mp4"))

    return videos


def organize_dataset():

    videos = find_video_files()

    if not videos:
        raise RuntimeError(
            "No MP4 videos found in the extracted dataset."
        )

    classes = {}

    for video in videos:

        # Expected structure:
        # gesture_name/hand_only/videos/video.mp4
        parts = video.parts

        try:
            index = next(
                i for i, part in enumerate(parts)
                if part.lower() in ("hand_only", "full_body")
            )

            label = parts[index - 1]

        except (StopIteration, IndexError):
            label = video.parent.parent.parent.name

        classes.setdefault(label, []).append(video)

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    print("\nCreating training and testing folders...")

    for label, files in classes.items():

        random.shuffle(files)

        # Keep at least one video for testing when possible
        if len(files) > 1:
            split_index = max(1, int(len(files) * 0.8))
            split_index = min(split_index, len(files) - 1)
        else:
            split_index = len(files)

        train_files = files[:split_index]
        test_files = files[split_index:]

        for split, selected in [
            ("train", train_files),
            ("test", test_files)
        ]:

            class_dir = OUTPUT_DIR / split / label
            class_dir.mkdir(parents=True, exist_ok=True)

            for video in selected:
                destination = class_dir / video.name
                shutil.copy2(video, destination)

        print(
            f"{label}: "
            f"{len(train_files)} training, "
            f"{len(test_files)} testing"
        )

    print("\nDataset preparation completed!")
    print("Dataset location:", OUTPUT_DIR)


if __name__ == "__main__":

    try:
        archive = download_dataset()
        extract_dataset(archive)
        organize_dataset()

    except Exception as error:
        print("\nDataset preparation failed:")
        print(error)

