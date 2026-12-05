# NVDA dataset versions

The DVC dataset is dataset/nvda_history.csv. Both versions filter NVDA from the
provided all_stocks_5yr.csv, sort by session date, and retain date, open, high,
low, close, and volume.

The first snapshot contains 982 sessions from 2013-02-08 to 2016-12-30.
SHA-256: e457b2cdfe5b710a82a1e80bf5f2ffc6a020f4c5e87192d7f2242387db884cd8

The packaged DVC remote lives in dvc-storage/. Run dvc pull after cloning this
branch to restore its current CSV. Set DATASET_PATH=/data/nvda_history.csv
when using this file with the Compose training command.

The second snapshot extends the first by 277 sessions, for 1,259 sessions
through 2018-02-07. SHA-256:
7d6111d0d9ec78b6b310038e1a65dd78ac76769dde5d3c96e46cdef531e17d48

List both revisions with:

    git log --oneline -- dataset/nvda_history.csv.dvc

Compare their DVC hashes from the tip of this branch with:

    dvc diff --show-hash HEAD~1 HEAD

Restore the older snapshot separately with:

    dvc get . dataset/nvda_history.csv --rev HEAD~1 --out nvda_history_v1.csv

## Synthetic volume drift fixture

The separate file dataset/nvda_history_drift.csv is for validation and drift
testing. Keep dataset/nvda_history.csv as the real training snapshot.

Both datasets have 1,259 sessions through 2018-02-07. The fixture multiplies
volume for the final 250 sessions by alternating 2 and 10, starting with 2 on
2017-02-10. Earlier rows, dates and OHLC values are unchanged. The
mean volume over the affected period rises from 17,049,962 to 99,716,732
shares. SHA-256 of the fixture: b4bbe21f940816632bff9b51f0f96e5182f4c687f0b33b6e7cac45d642662114

| Compare | Change |
| --- | --- |
| Initial vs full history | 277 real sessions appended |
| Full history vs drift fixture | 250 volumes changed; no dates or prices changed |
| Initial vs drift fixture | 277 dates added; 250 of those added dates have synthetic volume |

On this branch, compare the version storage with:

    dvc diff --show-hash 8ca063f e717cf9
    dvc diff --show-hash e717cf9 HEAD

The second diff reports an added file because the real snapshot and synthetic
fixture are stored side by side. Use these commands to inspect their actual
CSV differences:

    dvc pull
    git diff --no-index -- dataset/nvda_history.csv dataset/nvda_history_drift.csv
