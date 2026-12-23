import os
import hashlib
from collections import Counter

root = "data"
splits = ["train", "valid", "test"]
classes = ["INR_Counterfeit", "INR_Genuine"]

hashes = {}

for split in splits:
    hashes[split] = []

    for category in classes:
        folder = os.path.join(root, split, category)

        for filename in os.listdir(folder):
            path = os.path.join(folder, filename)

            if os.path.isfile(path):
                with open(path, "rb") as file:
                    file_hash = hashlib.md5(file.read()).hexdigest()

                hashes[split].append(file_hash)

sets = {split: set(values) for split, values in hashes.items()}

for split in splits:
    counts = Counter(hashes[split])
    repeated = sum(count - 1 for count in counts.values())

    print(f"\n{split.upper()}")
    print("Total files:", len(hashes[split]))
    print("Unique images:", len(counts))
    print("Repeated copies:", repeated)

print("\nCROSS-SPLIT DUPLICATES")
print("Train-Test:", len(sets["train"] & sets["test"]))
print("Train-Validation:", len(sets["train"] & sets["valid"]))
print("Validation-Test:", len(sets["valid"] & sets["test"]))