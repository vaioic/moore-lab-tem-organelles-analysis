from pathlib import Path

import pandas as pd

from shared.helper import clean_data

file = clean_data("../data/Dataset01/raw/Mouse192", "../data/Dataset01/annotations")
file = clean_data("../data/Dataset01/raw/Mouse194", "../data/Dataset01/annotations")
file = clean_data("../data/Dataset01/raw/Mouse195", "../data/Dataset01/annotations")
file = clean_data("../data/Dataset01/raw/Mouse196", "../data/Dataset01/annotations")
file = clean_data("../data/Dataset01/raw/Mouse201", "../data/Dataset01/annotations")
file = clean_data("../data/Dataset01/raw/Mouse206", "../data/Dataset01/annotations")

# Concatenate all the data into a single CSV-file
annotation_path = Path("../data/Dataset01/annotations")

csv_files = list(annotation_path.glob("*.csv"))

all_data = []

for f in csv_files:
    all_data.append(pd.read_csv(f))

df = pd.concat(all_data)

df.to_csv(annotation_path / "merged.csv", index=False)


# from shared.organelle_detector import train_rcnn

# train_rcnn(
#     "../data/Dataset01/clean/mouse192.csv",
#     "../test_train",
#     model_name="test_1",
#     validation_data_path=None,
#     num_epochs=5,
# )
