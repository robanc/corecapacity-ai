# Dataset License and Attribution

## 1. License Scope

The MIT license in this repository applies to the original CoreCapacity AI software and associated original documentation.

Third-party datasets and their adapted forms are not relicensed under MIT.

## 2. Source Dataset

- Dataset: CESNET-TimeSeries26
- Authors: Josef Koumar, Karel Hynek, Kamil Jeřábek, Pavel Šiška
- Publication year: 2026
- Version: Not specified in Zenodo metadata
- DOI: 10.5281/zenodo.21945629
- Source: https://zenodo.org/records/21945629
- Documentation: https://cesnet.github.io/cesnet-tszoo/cesnet_timeseries26/
- Network: CESNET3 research and education network

### HDF5 Distribution

- Distribution: CESNET-TimeSeries26 HDF5 files, part 4 of 4
- DOI: 10.5281/zenodo.23283552
- Source: https://zenodo.org/records/23283552
- Publication date: October 10, 2026
- License: CC BY 4.0
- TS-Zoo version: 2.3.0
- Raw file: CESNET-TimeSeries26-institutions-1_hour.h5
- Raw file size: 531400262 bytes
- SHA256: 57430eb3ea714cbeceb9b4c026010aa158b79432b7e1af291fc1cf1eebd7d49e

Both Zenodo record licenses were verified through the official Zenodo API on December 28, 2026.

The local HDF5 checksum matches the expected checksum published in the CESNET TS-Zoo library.

## 3. Dataset License

The original CESNET-TimeSeries26 dataset and its HDF5 distribution are licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). CoreCapacity AI redistributes its adapted historical traffic data under CC BY 4.0.

License reference:

https://creativecommons.org/licenses/by/4.0/

Original dataset ownership and attribution remain with the respective dataset creators and rights holders.

## 4. Dataset Usage

CoreCapacity AI uses the institution-level dataset with one-hour aggregation.

The project uses traffic observations from October 2023 through June 2026 to demonstrate network traffic forecasting and capacity planning.

The original dataset is acquired through the CESNET TS-Zoo library.

## 5. Modifications to the Original Data

CoreCapacity AI performs the following transformations:

- Selects 10 institutions using training-period data coverage.
- Converts source time identifiers to UTC timestamps.
- Reindexes institution traffic onto an hourly time grid.
- Preserves missing traffic observations rather than replacing them with zero.
- Derives hourly average throughput from traffic volume.
- Creates chronological training, validation, and test partitions.
- Generates historical lag, rolling-window, and calendar features.
- Converts prepared data into Apache Parquet format.

The processed hourly traffic artifact is an adapted subset of the original CESNET dataset.

These transformations were performed by Rolando Bancod for CoreCapacity AI.

## 6. Citation

Koumar, J., Hynek, K., Jeřábek, K., and Šiška, P. (2026). CESNET-TimeSeries26: A Multi-Year Network Traffic Time Series Dataset for Annual Seasonality, Concept Drift, and Long-Term Anomaly Detection. Zenodo.

https://doi.org/10.5281/zenodo.21945629

The CESNET documentation also requests citation of the CESNET-TimeSeries24 paper:

https://doi.org/10.1038/s41597-025-04603-x

## 7. Limitations and Disclaimer

The dataset represents traffic from a research and education network, not direct measurements from a commercial 4G or 5G packet core.

CoreCapacity AI demonstrates forecasting and capacity planning methods using this dataset.

Hourly average throughput does not represent instantaneous peak network demand.

The project is independently developed and is not affiliated with or endorsed by CESNET or the original dataset authors.
