import os
import json
import numpy as np

DATA_DIR = "data"

for label in os.listdir(DATA_DIR):
    folder = os.path.join(DATA_DIR, label)
    if not os.path.isdir(folder):
        continue

    for fname in os.listdir(folder):
        if fname.endswith(".json"):
            fpath = os.path.join(folder, fname)
            with open(fpath, "r") as f:
                data = json.load(f)

            arr = np.array(data)
            new_name = fname.replace(".json", ".npy")
            np.save(os.path.join(folder, new_name), arr)
            print("Converted:", fname, "→", new_name)
