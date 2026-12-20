# Predicción del GRD — hierarchical family + severity model (MSI608, UNAB)

Course project for **MSI608 (Tópico de Especialidad en Ciencia de Datos)** at UNAB: assign the Chilean
**GRD** (Grupo Relacionado por el Diagnóstico, IR-GRD v3.1) of a hospital discharge from its coded data
(ICD-10 diagnoses, ICD-9-MC procedures, age and sex).

- Repository: https://github.com/Vicente-FG/msi608-prediccion-grd *(public, branch `main`)*
- Paper (IEEE Access): sources in `docs/paper/` — Overleaf: `<OVERLEAF_URL>` *(pending)*
- Final model: `models/final/hierarchical_model.joblib` + `models/final/metadata.json`

> **Scope, stated up front:** the GRD is *derived* from the input variables by the grouper. 14,394 of the
> 14,405 distinct input vectors in this dataset map to exactly one GRD, so the model **reproduces the
> grouper** — it does **not** predict the GRD at admission and must not be used clinically. See
> `docs/adr/0002-fuga-y-validacion.md`.

## The hierarchical target

A GRD code has 6 digits: the first 5 are the **family** (210 classes) and the last digit is the
**severity** level (3 classes). The final model predicts both levels and combines them:

| Level | Classes | Definition |
|---|---|---|
| Family | 210 | `grd_code[:5]` |
| Severity | 3 | `grd_code[5]` → 1 / 2 / 3 (7,314 / 3,451 / 3,796 rows = 50.2 % / 23.7 % / 26.1 %) |
| GRD | 526 | family ⊕ severity (178 of 210 families have 2 or more severity levels) |

`M1` chains two LightGBM models — `P1(family | x)` and `P2(severity | x, family)` — and takes the product
rule over the top-5 families of `P1`, masking out the (family, severity) pairs that do not exist among the
526 observed pairs. Long tail: the most frequent class (146101 PH CESÁREA) is 5.58 % of discharges, 76
classes have a single example and 119 codes cover 80 % of the rows.

## Repository structure

```text
proyecto1-2026/
├── .github/workflows/ci.yml         # pytest on push / pull request to main
├── README.md
├── data_manifest.json               # SHA-256 of every file in dataset/
├── pytest.ini                       # pythonpath = ., testpaths = tests
├── requirements.txt                 # pinned dependencies (==)
├── dataset/                         # read-only inputs; the pipeline never writes here
│   ├── dataset_elpino.csv           # 14,561 x 68 discharges (SHA-256 verified on every read)
│   ├── CIE-10.xlsx / CIE-9.xlsx     # code catalogs
│   ├── IR-GRD V3.1 CON PRECIOS FONASA 2016.xlsx
│   ├── Tablas maestras bases GRD.xlsx
│   └── analisis_base.ipynb          # reference notebook from the course (not used by the pipeline)
├── docs/
│   ├── adr/0001-target-jerarquico.md
│   ├── adr/0002-fuga-y-validacion.md
│   ├── adr/0003-seleccion-de-modelo.md
│   ├── data_card.md
│   ├── model_card.md
│   ├── paper/                       # IEEE Access manuscript sources (refs.bib, literature_matrix.md)
│   └── presentation/                # avance_2026-12-19.pptx + guion_avance.md
├── grd/                             # package: config, data, features, metrics, models, train, evaluate, predict
├── models/final/                    # hierarchical_model.joblib (13.4 MB) + metadata.json
├── notebooks/01_eda_calidad.ipynb   # EDA notebook reusing scripts/01_eda.py
├── reports/
│   ├── eda/{tables,figures}/        # data-quality tables and figures
│   ├── results/                     # metrics.json, metrics_quick.json, splits.json, learning_curves.json,
│   │                                # example_prediction.json, predictions_sample.csv, tables/, figures/
│   └── run_manifest.json            # environment + recorded runs (quick, cv, evaluate, figures)
├── scripts/                         # 01_eda.py, 02_train.py, 03_evaluate.py, 04_figures.py,
│                                    # 05_build_presentation.py, predict.py, run_all.ps1
└── tests/                           # test_data.py, test_features.py, test_metrics.py, test_train_smoke.py
```

## Requirements & setup

Python **3.12** (the recorded run used 3.12.10 on Windows 11). All commands below are PowerShell 5.1 and
must be run **from the repository root**.

```powershell
# 1. Create the virtual environment.
#    On the development machine `python` is NOT on PATH (a broken Microsoft Store alias),
#    so the interpreter is called by absolute path. On another machine use your own Python 3.12.
& 'C:\Users\veflo\AppData\Local\Programs\Python\Python312\python.exe' -m venv .venv

# 2. Install the pinned dependencies.
& '.\.venv\Scripts\python.exe' -m pip install --upgrade pip
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt

# 3. Run the test suite (47 tests).
& '.\.venv\Scripts\python.exe' -m pytest -q
```

**Notebook note.** `nbconvert` is pinned to **7.16.4** because 7.18 does not import on the development
machine (blocked `turbohtml` DLL). To re-execute `notebooks/01_eda_calidad.ipynb` there, register the
kernel in the venv and point `JUPYTER_PATH` at it:

```powershell
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
& '.\.venv\Scripts\python.exe' -m ipykernel install --sys-prefix --name python3 --display-name 'Python 3 (proyecto1-2026 venv)'
& '.\.venv\Scripts\python.exe' -m nbconvert --to notebook --execute --inplace .\notebooks\01_eda_calidad.ipynb
```

(`--inplace` rewrites the notebook; revert it with git if you do not want the outputs committed.)

## Reproducing the results

```powershell
# Whole chain: EDA -> training (--cv) -> evaluation -> figures
powershell -ExecutionPolicy Bypass -File .\scripts\run_all.ps1
```

`run_all.ps1` runs exactly four steps (`01_eda.py`, `02_train.py --cv`, `03_evaluate.py`,
`04_figures.py`); batch prediction is a separate command. Each step was executed individually on the
development machine; **the full end-to-end `run_all.ps1` run is still pending verification** — treat the
chain as unverified until someone runs it in one go.

Step by step:

```powershell
& '.\.venv\Scripts\python.exe' .\scripts\01_eda.py          # quality tables + figures in reports/eda/
& '.\.venv\Scripts\python.exe' .\scripts\02_train.py --cv   # ~15 min recorded (14.6 min); writes metrics.json + the final bundle
& '.\.venv\Scripts\python.exe' .\scripts\03_evaluate.py     # ~2 min recorded (108 s); comparison, per-class, rarity, ablation tables
& '.\.venv\Scripts\python.exe' .\scripts\04_figures.py      # seconds; PNG figures at 300 dpi, white background
```

Useful variants: `02_train.py --quick` (preliminary run, ~2.4 min), `02_train.py --cv --refit-full`
(also retrains on 100 % of the rows for deployment — **not executed** for the published bundle),
`03_evaluate.py --skip-ablation` (saves ~6 min).

## Using the final model

```powershell
& '.\.venv\Scripts\python.exe' .\scripts\predict.py `
    --input .\dataset\dataset_elpino.csv `
    --output .\reports\results\predictions_sample.csv
```

- The input CSV must contain exactly the 68 raw columns of the dataset (`;` or `,` separated). The `GRD`
  column is validated but **never used as a feature**.
- Output columns: `family_pred`, `family_prob`, `severity_pred`, `severity_prob`, `grd_pred`,
  `grd_desc_pred`.
- Codes are written as text with the leading zero preserved; re-read with
  `dtype={"family_pred": str, "grd_pred": str}`.
- Options: `--rows N` (first N rows only) and `--bundle <path>` (alternative model bundle).

## Model & results summary

Final model **M1**: two chained LightGBM models (210 families + 3 severities), 6,231 sparse features,
product rule over the top-5 families with the valid-pair mask. Test = fold 0 (n = 2,910, untouched
during development).

| Candidate | Test exact-match GRD | Family macro-F1 | Severity macro-F1 | Weight MAE |
|---|---|---|---|---|
| B0 — Dummy (most frequent family + severity prior) | 0.0540 | 0.0009 | 0.2226 | 0.5123 |
| B1 — Multinomial logistic regression (526 classes, balanced) | 0.6691 | **0.5392** | 0.7621 | 0.1341 |
| B2 — Decision tree (reference notebook baseline) | 0.6316 | 0.4155 | 0.7281 | 0.1740 |
| C1 — Flat LightGBM (526 classes) | 0.6698 | 0.4264 | 0.7661 | 0.1350 |
| **M1 — Hierarchical chained LightGBM** | **0.7818** | 0.4644 | **0.9096** | **0.0885** |

M1 also leads on combined macro-F1 (0.4503), combined top-3 (0.8990), family top-3/top-5
(0.9175 / 0.9392) and severity accuracy (0.9220). **Honest trade-off:** B1 wins family macro-F1 because
of `class_weight='balanced'`; M1 wins the end-to-end GRD objective, which is the selection criterion
(`docs/adr/0003-seleccion-de-modelo.md`). Full metrics: `models/final/metadata.json` and
`reports/results/metrics.json`; per-class, rarity and ablation tables in `reports/results/tables/`.

## Data

`dataset/dataset_elpino.csv` — 14,561 discharges × 68 columns (35 ICD-10 diagnosis columns, 30 ICD-9-MC
procedure columns, age, sex, GRD), no PII (no names, RUT, IDs or dates). SHA-256
`9817def946cf671c1d1c22f54b9cbaf50bcffd314a12e84c7b0b63b6d20fdfbe`, verified against
`data_manifest.json` on every read. Published in this repository with the project owner's authorization;
the original provenance and license of the CSV are **not verified**. Details, quality statistics and
catalog coverage: `docs/data_card.md`.

## Documentation

- `docs/model_card.md` — architecture, protocol, metrics, limitations, ethics.
- `docs/data_card.md` — provenance, schema, quality, intended and out-of-scope uses.
- `docs/adr/0001-target-jerarquico.md` — why family + severity instead of 526 flat classes.
- `docs/adr/0002-fuga-y-validacion.md` — construction leakage, forbidden features, grouped validation.
- `docs/adr/0003-seleccion-de-modelo.md` — candidates, selection rule, B1 vs M1 trade-off.
- `docs/paper/` — IEEE Access manuscript sources; `docs/presentation/` — progress presentation
  (19 Dec 2026) and its script.

## Paper (IEEE Access)

Sources live in `docs/paper/` (bibliography and literature matrix; manuscript files are added there as
they are written) and are intended for Overleaf: `<OVERLEAF_URL>` *(pending)*. The final PDF and the
author line with RUTs are pending.

## Reproducibility notes

- Seed 42 everywhere (`GRD_SEED` overrides it); LightGBM runs with `deterministic=True`,
  `force_col_wise=True` and `num_threads=4`.
- Splits are deterministic and grouped by the SHA-1 of the raw input vector; indices are versioned in
  `reports/results/splits.json`.
- Exact library versions are pinned in `requirements.txt` and recorded in `models/final/metadata.json`
  and `reports/run_manifest.json`.
- Results may differ slightly on another machine or OS (thread scheduling, BLAS, library versions).

## Limitations

1. **Leakage by construction** — the GRD is derived from the inputs, so the metrics measure fidelity to
   the grouper, not prediction at admission.
2. **Long tail** — exact-match is 0.1200 for families with 1–4 examples versus 0.8814 for families with
   100 or more; 76 classes have a single example.
3. **Neonatal ambiguity** — 11 input vectors (126 rows, all age 0) map to more than one GRD because
   birth weight is missing.
4. **No external or temporal validation** — no discharge date and no second data source.

## License

**TODO — license to be chosen by the repository owner.** No license file is committed yet. The dataset is
published with the owner's authorization; the original license of the CSV is unverified (see
`docs/data_card.md`).

## Citation

```text
TODO — citation to be completed once the paper and the repository URL are final.
```

## Acknowledgements

Course **MSI608 — Tópico de Especialidad en Ciencia de Datos**, Universidad Andrés Bello (UNAB), 2026.
The IR-GRD v3.1 catalog with FONASA 2016 prices and the ICD-10 / ICD-9-MC catalogs were provided with the
course dataset.

---

## Resumen en español

Proyecto 1 de MSI608 (UNAB): asignar el GRD de egresos hospitalarios chilenos con un modelo **jerárquico**
(familia de 5 dígitos + severidad de 1 dígito) entrenado sobre 14.561 egresos. El modelo final **M1** son
dos LightGBM encadenados con regla de producto y máscara de pares válidos: en el fold de test
(n = 2.910) alcanza exact-match del GRD 0,7818, macro-F1 de familia 0,4644, macro-F1 de severidad 0,9096
y MAE del Peso v31 0,0885. **Advertencia de alcance:** el GRD se deriva de las variables de entrada, así
que el modelo reproduce el agrupador y no predice al ingreso. Documentación en `docs/model_card.md`,
`docs/data_card.md` y `docs/adr/`.
