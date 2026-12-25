"""Inspect native CESNET dataset extraction methods."""

import inspect
from ingest import load_dataset

dataset = load_dataset()

methods = [
    "get_available_ts_indices",
    "get_feature_names",
    "get_all_df",
    "get_all_numpy",
    "get_additional_data",
    "set_dataset_config_and_initialize",
    "update_dataset_config_and_initialize",
]

for name in methods:
    method = getattr(dataset, name)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    print(inspect.signature(method))
    print(inspect.getdoc(method))

print("\n=== DATASET CONFIG ===")
print(dataset.dataset_config)

