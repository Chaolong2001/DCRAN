# DCRAN

DCRAN detects early bearing faults from vibration signals under changing operating conditions. It combines a trainable FIR filter bank and frequency-band stability attention with BYOL, linear MMD, and hypersphere alignment. For each deployment, it freezes the encoder, adapts a variational head on the first 100 healthy windows, and maps later windows to a risk score with an empirical cumulative distribution function (ECDF).

## Install

Use Python 3.9. The default device is CPU. Use `--device gpu` with a compatible TensorFlow GPU setup.

```sh
python -m pip install -r requirements.txt
```

## Data

Place input MAT files in `data/mat/` or pass `--data-root` before the subcommand. Each matrix contains one vibration waveform per row in chronological order. The loader converts each waveform to 2,048 points and uses source-domain statistics for normalization.

| Data | Files and MAT variable | Purpose |
| --- | --- | --- |
| XJTU-SY | `Bearing1_1.mat` through `Bearing1_5.mat`, `sample` | Source-domain training |
| PHM 2012 / FEMTO-ST | `B1_1.mat` and `B2_1.mat`, `H_data` | Auxiliary training and `task1`, respectively |
| HAUST | `haust_bearing1.mat` and `haust_bearing2.mat`, `H_data` | `task2` and `task3`, respectively |

Both HAUST files are bundled. For a Git checkout, run `git lfs pull` to retrieve them. When importing this folder into Git, run `git lfs install` before staging files. The two HAUST paths are already tracked by the included Git LFS configuration. [GitHub Git LFS guide](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)

Obtain XJTU-SY and PHM from their providers. Use `python scripts/convert_csv.py --help` to convert provider CSVs to the MAT format. Select the acceleration column and windowing explicitly. [XJTU-SY](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) · [PHM 2012 / FEMTO-ST](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/#10-femto-bearing)

## Train and evaluate

Run the commands from the project directory. Use a fresh output directory for each run.

```sh
python -m dcran prepare
python -m dcran prepare --task task2 --task task3
python -m dcran train --output runs/dcran
python -m dcran evaluate --task task2 --checkpoint runs/dcran --output runs/haust-bearing1
python -m dcran evaluate --task task3 --checkpoint runs/dcran --output runs/haust-bearing2
```

`config.json` holds the input filenames and model settings. Evaluation writes a CSV with window indices, scores, and band weights, plus a JSON file with the warning time, lead time, and false-alarm count. The default alarm requires five consecutive scores above 0.5.
