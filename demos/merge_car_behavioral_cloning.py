"""Merge Udacity simulator captures and verify the standalone dataset."""

import argparse
import csv
import filecmp
from itertools import chain
from pathlib import Path, PureWindowsPath
import shutil
from tempfile import TemporaryDirectory


HEADER = ("center", "left", "right", "steering", "throttle", "brake", "speed")
LOG_NAME = "driving_log.csv"


def read_capture(root):
    images = {}
    for image in (root / "IMG").iterdir():
        key = image.name.casefold()
        if not image.is_file() or key in images:
            raise ValueError(f"Unexpected or duplicate entry in IMG: {image}")
        images[key] = image

    rows = []
    referenced = set()
    with (root / LOG_NAME).open(encoding="utf-8-sig", newline="") as log:
        reader = csv.reader(log)
        first = next(reader, [])
        has_header = tuple(value.strip().lower() for value in first) == HEADER
        records = reader if has_header else chain([first], reader)
        for line, fields in enumerate(records, start=2 if has_header else 1):
            if len(fields) != len(HEADER):
                raise ValueError(f"{root / LOG_NAME}:{line}: expected {len(HEADER)} columns")
            row = [field.strip() for field in fields]
            for camera, path in enumerate(row[:3]):
                key = PureWindowsPath(path).name.casefold()
                if key not in images:
                    raise ValueError(f"{root / LOG_NAME}:{line}: missing image {path!r}")
                referenced.add(key)
                row[camera] = f"IMG/{images[key].name}"
            rows.append(row)

    unreferenced = images.keys() - referenced
    if unreferenced:
        raise ValueError(f"{root}: {len(unreferenced)} images have no driving record")
    if not rows:
        raise ValueError(f"{root}: no driving records")
    return rows, images


def verify_dataset(root, expected_rows, source_images):
    with (root / LOG_NAME).open(encoding="utf-8", newline="") as log:
        reader = csv.reader(log)
        if tuple(next(reader, [])) != HEADER or list(reader) != expected_rows:
            raise ValueError(f"{root / LOG_NAME}: records differ from the expected merge")

    image_dir = root / "IMG"
    expected_names = {image.name for image in source_images}
    actual_names = {image.name for image in image_dir.iterdir()}
    if actual_names != expected_names:
        raise ValueError(
            f"{image_dir}: {len(expected_names - actual_names)} missing and "
            f"{len(actual_names - expected_names)} unexpected image files"
        )
    for source in source_images:
        if not filecmp.cmp(source, image_dir / source.name, shallow=False):
            raise ValueError(f"Image copy differs from its source: {image_dir / source.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Original capture directory")
    parser.add_argument("--extra", type=Path, required=True, help="Additional capture directory")
    parser.add_argument("--output", type=Path, required=True, help="Merged dataset directory")
    parser.add_argument("--verify-only", action="store_true", help="Check an existing merge")
    args = parser.parse_args()

    base, extra, output = (path.resolve() for path in (args.base, args.extra, args.output))
    try:
        for source in (base, extra):
            if output.is_relative_to(source) or source.is_relative_to(output):
                raise ValueError(f"Source and destination directories overlap: {source}, {output}")
        if not args.verify_only and output.exists():
            raise FileExistsError(f"Destination already exists: {output}")

        base_rows, base_images = read_capture(base)
        extra_rows, extra_images = read_capture(extra)
        collisions = base_images.keys() & extra_images.keys()
        if collisions:
            raise ValueError(f"{len(collisions)} image names occur in both sources")
        rows = base_rows + extra_rows
        images = [*base_images.values(), *extra_images.values()]

        if args.verify_only:
            verify_dataset(output, rows, images)
        else:
            with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temp:
                staging = Path(temp).resolve()
                if staging.parent != output.parent:
                    raise ValueError(f"Temporary directory resolved outside {output.parent}")
                image_dir = staging / "IMG"
                image_dir.mkdir()
                for source in images:
                    shutil.copyfile(source, image_dir / source.name)
                with (staging / LOG_NAME).open("w", encoding="utf-8", newline="") as log:
                    writer = csv.writer(log)
                    writer.writerow(HEADER)
                    writer.writerows(rows)
                verify_dataset(staging, rows, images)
                if output.exists():
                    raise FileExistsError(f"Destination already exists: {output}")
                staging.rename(output)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")

    print(f"Verified {output}")
    print(f"{len(base_rows)} original + {len(extra_rows)} additional = {len(rows)} records")
    print(f"{len(images)} byte-identical image copies")


if __name__ == "__main__":
    main()
