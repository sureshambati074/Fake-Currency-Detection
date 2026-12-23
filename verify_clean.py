
import os
import re
from collections import defaultdict

splits = ["train", "valid", "test"]
classes = ["INR_Counterfeit", "INR_Genuine"]

groups = defaultdict(set)

for split in splits:
    for category in classes:
        folder = os.path.join("data_clean", split, category)

        for filename in os.listdir(folder):
            name = os.path.splitext(filename)[0]
            name = re.sub(r"^aug_\d+_", "", name, flags=re.I)
            name = re.sub(r"_aug\d+$", "", name, flags=re.I)

            groups[category, name.lower()].add(split)

print("CLEAN DATASET VERIFICATION")

for category in classes:
    print(f"\n{category}")

    for split in splits:
        count = sum(
            split in locations
            for (cat, name), locations in groups.items()
            if cat == category
        )
        print(f"{split}: {count} groups")

overlaps = [
    (category, name, locations)
    for (category, name), locations in groups.items()
    if len(locations) > 1
]

print("\nCross-split overlapping groups:", len(overlaps))
