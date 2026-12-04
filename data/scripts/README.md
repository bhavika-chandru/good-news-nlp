# Getting the data

The project uses the Upworthy Research Archive (Matias et al., 2021, *Scientific Data* 8:195, CC BY 4.0), hosted at https://osf.io/jd64p/.

**Automatic:**

```bash
python data/scripts/download_data.py                 # exploratory file (development)
python data/scripts/download_data.py --confirmatory  # also the confirmatory file (final evaluation only)
```

**By hand (if OSF blocks the script):** open https://osf.io/jd64p/, go to `upworthy-archive-datasets/` and download

- `upworthy-archive-exploratory-packages-03.12.2020.csv`
- `upworthy-archive-confirmatory-packages-03.12.2020.csv`

into `data/raw/`. Do not open or analyse the confirmatory file until the final evaluation.

**Then build the pairs:**

```bash
python -m src.preprocessing --config configs/config.yaml   # data/processed/pairs_*.csv
python -m src.make_folds                                    # 5 folds by story for cross-validation
python -m src.make_confirmatory                             # final evaluation pairs
```
