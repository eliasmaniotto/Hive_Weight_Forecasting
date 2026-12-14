# Code of the paper

**Forecasting Honey Production from Hive Weight: Model Choice and the Value of Weather**

Authors: Alessio Brini, Elia Smaniotto

This repository contains the code only. The hive-weight data are proprietary and are not included. ERA5 weather data can be downloaded from the Copernicus Climate Data Store.

## Folders

- **00_Data**: place the hive-weight file `2022_MAR-OCT.csv` here (not provided).
- **01_Preliminaries**: cleans the hive data and builds the hourly dataset, predictors and target.
- **02_Weather_data_ERA5**: interpolates ERA5 weather to each hive and builds weather predictors.
- **03_Merging**: merges hive and weather data into the common datasets.
- **04_Model_Inputs**: builds train, validation and test sets for the Early, Mid and Late windows, plus the oracle datasets.
- **05_Preliminary_Statistics**: descriptive statistics, tables and figures.
- **06_Models**: main models for H and HW datasets.
- **07_Statistical_Tests**: Diebold-Mariano tests, Model Confidence Set, accuracy tables.
- **08_Ablations**: pooling ablations for LSTM and TE (Appendix D.1).
- **09_Foundation_models**: foundation-model benchmark.
- **10_Feature_Importance**: grouped permutation importance for TE, XGB and TFT.
- **11_Oracle_Weather**: separate experiment with realized future weather.
