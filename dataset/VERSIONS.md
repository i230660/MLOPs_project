# NVDA dataset versions

The DVC dataset is dataset/nvda_history.csv. Both versions filter NVDA from the
provided all_stocks_5yr.csv, sort by session date, and retain date, open, high,
low, close, and volume.

The first snapshot contains 982 sessions from 2013-02-08 to 2016-12-30.
SHA-256: e457b2cdfe5b710a82a1e80bf5f2ffc6a020f4c5e87192d7f2242387db884cd8

The packaged DVC remote lives in dvc-storage/. Run dvc pull after cloning this
branch to restore its current CSV. Set DATASET_PATH=/data/nvda_history.csv
when using this file with the Compose training command.
