
import os
import re
import random
import shutil
from collections import defaultdict

SOURCE = "data"
DESTINATION = "data_clean"

CLASSES = ["INR_Counterfeit", "INR_Genuine"]
SPLITS = ["train", "valid", "test"]

random.seed(42)


def get_group_name(filename):
    name = os.path.splitext(filename)[0]

    # Remove augmentation prefixes
    name = re.sub(
        r"^aug_\d+_",
        "",
        name,
        flags=re.IGNORECASE
    )

    # Remove augmentation suffixes
    name = re.sub(
        r"_aug\d+$",
        "",
        name,
        flags=re.IGNORECASE
    )

    return name.lower()


def main():
    for split in SPLITS:
        for category in CLASSES:
            os.makedirs(
                os.path.join(DESTINATION, split, category),
                exist_ok=True
            )

    for category in CLASSES:
        groups = defaultdict(list)

        # Collect all images from every original split
        for split in SPLITS:
            folder = os.path.join(SOURCE, split, category)

            for filename in os.listdir(folder):
                source_path = os.path.join(folder, filename)

                if not os.path.isfile(source_path):
                    continue

                if os.path.splitext(filename)[1].lower() not in [
                    ".jpg", ".jpeg", ".png"
                ]:
                    continue

                group = get_group_name(filename)
                groups[group].append(source_path)

        group_names = list(groups.keys())
        random.shuffle(group_names)

        total = len(group_names)

        train_end = int(total * 0.70)
        valid_end = int(total * 0.85)

        assignments = {
            "train": group_names[:train_end],
            "valid": group_names[train_end:valid_end],
            "test": group_names[valid_end:]
        }

        print(f"\n{category}: {total} original groups")

        for split, selected_groups in assignments.items():
            destination = os.path.join(
                DESTINATION, split, category
            )

            copied = 0

            for group in selected_groups:
                for source_path in groups[group]:
                    filename = os.path.basename(source_path)

                    target_path = os.path.join(
                        destination, filename
                    )

                    # Avoid filename collisions
                    if os.path.exists(target_path):
                        base, ext = os.path.splitext(filename)
                        target_path = os.path.join(
                            destination,
                            base + "_copy" + ext
                        )

                    shutil.copy2(source_path, target_path)
                    copied += 1

            print(f"{split}: {len(selected_groups)} groups, "
                  f"{copied} images")

    print("\nClean dataset preparation completed.")
    print("Original dataset was not modified.")


if __name__ == "__main__":
    main()
