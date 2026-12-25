"""Download and initialize the CESNET-TimeSeries26 dataset."""

from pathlib import Path
from cesnet_tszoo.datasets import CESNET_TimeSeries26

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw"


def load_dataset():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"Data directory: {DATA_ROOT}", flush=True)
    print("Initializing CESNET-TimeSeries26...", flush=True)

    dataset = CESNET_TimeSeries26.get_dataset(
        data_root=str(DATA_ROOT),
        source_type="institutions",
        aggregation="1_hour",
        dataset_type="series_based",
        check_errors=False,
        display_details=True,
        download_source="auto",
    )

    return dataset


if __name__ == "__main__":
    dataset = load_dataset()

    print("\nDataset initialized successfully.")
    print("Dataset type:", type(dataset))

    print("\nAvailable public methods and attributes:")
    for name in dir(dataset):
        if not name.startswith("_"):
            print(name)
