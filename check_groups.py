
import os
import re
from collections import defaultdict

splits = ["train", "valid", "test"]
classes = ["INR_Counterfeit", "INR_Genuine"]

def get_original_name(filename):
    name = os.path.splitext(filename)[0]

    # Remove leading augmentation identifier, e.g. aug_1000_
    name = re.sub(r"^aug_\d+_", "", name, flags=re.IGNORECASE)

    # Remove trailing augmentation identifier, e.g. _aug2
    name = re.sub(r"_aug\d+$", "", name, flags=re.IGNORECASE)

    return name.lower()

groups = defaultdict(set)

for split in splits:
    for category in classes:
        folder = os.path.join("data", split, category)

        for filename in os.listdir(folder):
            if os.path.isfile(os.path.join(folder, filename)):
                original = get_original_name(filename)
                groups[(category, original)].add(split)

print("ORIGINAL IMAGE GROUPS")
for split in splits:
    count = sum(split in locations for locations in groups.values())
    print(f"{split}: {count} groups")

print("\nGROUPS APPEARING IN MULTIPLE SPLITS")

overlaps = [
    (category, name, locations)
    for (category, name), locations in groups.items()
    if len(locations) > 1
]

print("Overlapping groups:", len(overlaps))

for category, name, locations in overlaps[:20]:
    print(category, name, sorted(locations))
