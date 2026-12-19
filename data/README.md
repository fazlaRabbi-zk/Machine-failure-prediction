# Data

This project uses the **AI4I 2020 Predictive Maintenance Dataset** (synthetic), UCI Machine Learning Repository, dataset 601.

- **DOI:** [`10.24432/C5HS5C`](https://doi.org/10.24432/C5HS5C)
- **License:** CC BY 4.0 (credit the original dataset and author when reusing it)
- **Page:** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- **Introductory paper:** Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications.* AI4I 2020, pp. 69–74. https://doi.org/10.1109/AI4I49448.2020.00023

## Expected file

```text
data/ai4i2020.csv      # 10,000 rows x 14 columns
```

Columns: `UDI, Product ID, Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min], Machine failure, TWF, HDF, PWF, OSF, RNF`.

Download `ai4i2020.csv` from the UCI page ("Dataset Files") and save it in this folder. The notebook reads it from `data/ai4i2020.csv` relative to the repository root; to use another location, change `DATA_PATH` in Section 4 of the notebook.

> The `ucimlrepo` package returns features and targets as separate frames, so it does not reproduce this single CSV layout directly. Use the downloaded file.

## Committing the data

`.gitignore` does not exclude the CSV, so you may commit it (about 510 KB; CC BY 4.0 allows redistribution with attribution). If you leave it out, the notebook stops with a clear message pointing here.
