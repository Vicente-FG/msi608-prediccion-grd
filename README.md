# Predicción del GRD — hierarchical family + severity model (MSI608, UNAB)

Course project for **MSI608 (Tópico de Especialidad en Ciencia de Datos)** at UNAB: assign the Chilean
**GRD** (Grupo Relacionado por el Diagnóstico, IR-GRD v3.1) of a hospital discharge from its coded data
(ICD-10 diagnoses, ICD-9-MC procedures, age and sex).

- Repository: https://github.com/Vicente-FG/msi608-prediccion-grd *(public, branch `main`)*
- Paper (IEEE Access): sources in `docs/paper/` — Overleaf: `<OVERLEAF_URL>` *(placeholder pending
  completion by the repository owner; nothing is filled in until the project is uploaded)*
- Final model: `models/final/hierarchical_model.joblib` (M2, hierarchical MLP in PyTorch) +
  `models/final/metadata.json`; the M1 LightGBM bundle is retained in
  `models/final/hierarchical_lgbm.joblib` (+ `metadata_lgbm.json`)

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

**M2** is a hierarchical MLP in PyTorch (`grd/nn.py::HierarchicalMLP`) over the 6,231 sparse columns of
the project `FeatureSpec`:

- **Input:** sparse matrix (CSR) of 6,231 columns → sparse tensor: 3,385 ICD-10 codes, 843 ICD-9-MC codes,
  1,853 principal diagnosis/procedure one-hots, 142 chapter/category counts and 8 numeric columns.
- **Trunk:** `Linear(6,231 → 256)` → ReLU → Dropout(0.2) → `Linear(256 → 128)` → ReLU → Dropout(0.2).
- **Heads:** family `Linear(128 → 210)`; severity `Linear(128 + 210 → 64)` → ReLU → Dropout(0.2) →
  `Linear(64 → 3)`, conditioned on the one-hot of the family (true family during training, candidate
  family at inference).
- **Decision:** product rule `P(family) · P(severity | family)` over the top-5 families of `P1`, masking
  out the (family, severity) pairs that do not exist among the 526 observed pairs.
- **Training:** AdamW, `lr` 1e-3, `weight_decay` 1e-4, batch 128, dropout 0.2, early stopping on the
  validation combined macro-F1 (patience 12), seed 42; 54 epochs for the final refit.

Long tail: the most frequent class (146101 PH CESÁREA) is 5.58 % of discharges, 76 classes have a
single example and 119 codes cover 80 % of the rows.

## Repository structure

```text
proyecto1-2026/
├── .github/workflows/ci.yml         # pytest on push / pull request to main
├── README.md
├── data_manifest.json               # SHA-256 of every file in dataset/
├── pytest.ini                       # pythonpath = ., testpaths = tests
├── requirements.txt                 # pinned dependencies (==), incl. torch per platform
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
├── grd/                             # package: config, data, features, metrics, models, nn, train, evaluate, predict
├── models/final/                    # hierarchical_model.joblib (M2, 6.37 MB (6.08 MiB; 6,372,641 bytes)) + metadata.json
│                                    # hierarchical_lgbm.joblib (M1, 13.38 MB (12.76 MiB; 13,380,315 bytes)) + metadata_lgbm.json
├── notebooks/01_eda_calidad.ipynb   # EDA notebook reusing scripts/01_eda.py
├── reports/
│   ├── eda/{tables,figures}/        # data-quality tables and figures
│   ├── results/                     # metrics.json, splits.json, learning_curves.json,
│   │                                # example_prediction.json, predictions_sample.csv, tables/, figures/
│   └── run_manifest.json            # environment + recorded runs (quick, cv, evaluate, figures)
├── scripts/                         # 01_eda.py, 02_train.py, 03_evaluate.py, 04_figures.py,
│                                    # 05_build_presentation.py, predict.py, run_all.ps1
└── tests/                           # test_data.py, test_features.py, test_metrics.py, test_nn.py, test_train_smoke.py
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

# 3. Run the test suite.
& '.\.venv\Scripts\python.exe' -m pytest -q
```

**PyTorch on Windows: the PyPI wheel is CPU-only.** A plain `pip install torch` on Windows installs a
CPU build, so the GPU candidates (M2, M3) would train on the CPU. For the GPU, install the official
CUDA build explicitly:

```powershell
& '.\.venv\Scripts\python.exe' -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

`requirements.txt` already pins the right build per platform (`torch==2.14.1+cu130` on Windows,
`torch==2.14.1+cpu` on Linux for the CI), but if the environment was created with a plain
`pip install torch`, reinstall the CUDA build with the command above. The recorded run used
**PyTorch 2.14.1+cu130 on an NVIDIA RTX 5060 Laptop GPU**.

**Device selection.** `scripts/02_train.py` accepts `--device auto|cpu|cuda`, applied to the neural
candidates M2 and M3:

| Value | Behaviour |
|---|---|
| `auto` (default) | CUDA when a GPU is available, CPU otherwise |
| `cpu` | forces the CPU — slower, but the run is **exactly reproducible** (the seed is fixed before the model is built, and the deterministic torch kernels apply; `tests/test_nn.py::test_initial_weights_depend_only_on_the_model_seed` and `::test_trained_weights_are_reproducible_with_the_same_seed`) |
| `cuda` | fails with a clear error when no GPU is present, instead of silently degrading to the CPU |

On GPU the reductions are not deterministic, so the protocol is reproducible only up to numerical
precision: comparing the two runs with the same seed, both versioned in
`reports/results/logs/02_train_cv.jsonl` and `reports/results/logs/02_train_cv_run1.jsonl`, the
largest difference is **0.008 in the fold-level exact match** and **0.017 in the fold-level family
macro-F1**, **0.017 and 0.040 on the held-out fold**, and **0.0001 and 0.0003 in the pooled
out-of-fold metrics**; the regenerated ablation, read from the versioned
`reports/results/logs/03_evaluate.jsonl`, varies by up to **0.0094 in family macro-F1** and
**0.0112 in weight MAE**. The selection decision is robust: M2 wins the criterion in both runs.

**Published bundle and seeding order.** `models/final/hierarchical_model.joblib` is the bundle
obtained in the versioned run and its metrics are the ones reported here. It was trained **before**
the seeding order was corrected —the model used to be built before the seed was fixed, so its
initialisation followed the global RNG state of the process— and therefore that artifact cannot be
reproduced bit for bit from its initialisation. From that version on, training with the same seed
on the same device is deterministic, with the caveat that GPU training keeps numerical variability
between runs because of the order of floating-point operations.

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

Run the steps in this order:

```powershell
& '.\.venv\Scripts\python.exe' .\scripts\01_eda.py          # quality tables + figures in reports/eda/
& '.\.venv\Scripts\python.exe' .\scripts\02_train.py --cv   # ~18 min recorded (17.9 min); writes metrics.json + the final bundle
& '.\.venv\Scripts\python.exe' .\scripts\03_evaluate.py     # ~1.5 min recorded (88 s); comparison, per-class, rarity, ablation tables
& '.\.venv\Scripts\python.exe' .\scripts\04_figures.py      # ~2 s recorded (1.9 s); PNG figures at 300 dpi, white background
& '.\.venv\Scripts\python.exe' .\scripts\05_build_presentation.py  # rebuilds docs/presentation/avance_2026-12-19.pptx
```

`02_train.py --cv` trains the seven candidates (B0, B1, B2, C1, M1, M2, M3) under the same protocol —
same `FeatureSpec`, same splits — and then refits the selected model (M2) on folds 1–4. Fold 0 was
neither used for training nor for hyperparameter tuning; the final model is selected with the
cross-validation metrics of folds 1–4 (ADR 0003); fold 0 is evaluated on the seven candidates to
build the published comparison table, but that evaluation does not intervene in the choice of the
final model (test, n = 2,910). The bundle and its metadata are written by the
script itself; `models/final/hierarchical_lgbm.joblib` keeps M1 when the winner is not M1.

The whole chain is also available as `run_all.ps1`:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_all.ps1
```

`run_all.ps1` runs exactly four steps (`01_eda.py`, `02_train.py --cv`, `03_evaluate.py`,
`04_figures.py`); batch prediction is a separate command. Each step was executed individually on the
development machine; **the full end-to-end `run_all.ps1` run is still pending verification** — treat the
chain as unverified until someone runs it in one go.

Useful variants: `02_train.py --quick` (preliminary run, ~2.8 min recorded), `02_train.py --cv
--refit-full` (also retrains on 100 % of the rows for deployment — **not executed** for the published
bundle), `02_train.py --cv --device cpu` (exactly reproducible, slower), `03_evaluate.py --skip-ablation`
(saves ~1 min).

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

Final model **M2**: a hierarchical MLP in PyTorch (trunk 6,231→256→128, family head 210, severity head
conditioned on the family one-hot), 6,231 sparse features, product rule over the top-5 families with the
valid-pair mask. Test = fold 0 (n = 2,910), evaluated once at the end to report the selected model.

| Candidate | Test exact-match GRD | Combined macro-F1 | Family macro-F1 | Severity macro-F1 | Weight MAE |
|---|---|---|---|---|---|
| B0 — Dummy (most frequent family + severity prior) | 0.0540 | 0.0003 | 0.0009 | 0.2226 | 0.5123 |
| B1 — Multinomial logistic regression (526 classes, balanced) | 0.6691 | 0.3680 | 0.5392 | 0.7621 | 0.1341 |
| B2 — Decision tree (reference notebook baseline) | 0.6316 | 0.2722 | 0.4155 | 0.7281 | 0.1740 |
| C1 — Flat LightGBM (526 classes) | 0.6698 | 0.3004 | 0.4264 | 0.7661 | 0.1350 |
| M1 — Hierarchical chained LightGBM (retained bundle) | 0.7818 | 0.4503 | 0.4644 | 0.9096 | 0.0885 |
| **M2 — Hierarchical MLP in PyTorch (final model)** | **0.8533** | **0.5911** | **0.6468** | **0.9156** | **0.0719** |
| M3 — Corrected course LSTM (`Embedding` → `LSTM(32)`) | 0.5574 | 0.1536 | 0.1510 | 0.8874 | 0.1634 |

M2 wins all five reported metrics, so there is no trade-off to declare against M1: +7.2 points of
exact-match, +18.2 of family macro-F1, +14.1 of combined macro-F1, +0.6 of severity macro-F1 and
−0.0166 of weight MAE. The final model is selected with the cross-validation metrics of folds 1–4
(ADR 0003), so the test fold plays no part in the choice, and the advantage is not an artefact of that
fold: on the 4 development folds M2 reaches 0.8290 ± 0.0051 exact-match against 0.7517 ± 0.0065 of M1
(family macro-F1 0.6268 against 0.4388 and combined macro-F1 0.5614 against 0.4063). The course LSTM
(M3) stays far behind (0.5574 exact-match): with 8,736 training rows, 210 classes and a 65-token
sequence it does not capture the interactions between codes that the dense MLP does. The selection rule
and the full ranking are in `docs/adr/0003-seleccion-de-modelo.md`. Full metrics:
`models/final/metadata.json` and `reports/results/metrics.json`; per-class, rarity and ablation tables
in `reports/results/tables/`.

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
- `docs/adr/0003-seleccion-de-modelo.md` — the seven candidates, the selection rule and the M2 vs M1
  comparison.
- `docs/paper/` — IEEE Access manuscript sources; `docs/presentation/` — progress presentation
  (deck updated 22 Dec 2026 with the final run; its script).

## Paper (IEEE Access)

The manuscript is written (6 pages: body + 22 verified references; the body is **3,875 counted words**,
within the ≈3,900-word budget for 6 pages) and the sources live in `docs/paper/` (bibliography and
literature matrix), ready to compile on Overleaf: `<OVERLEAF_URL>`
*(placeholder pending completion by the repository owner)*. The final PDF and the author line with RUTs
are pending.

## Reproducibility notes

- Seed 42 everywhere (`GRD_SEED` overrides it); LightGBM runs with `deterministic=True`,
  `force_col_wise=True` and `num_threads=4`.
- Splits are deterministic and grouped by the SHA-1 of the raw input vector; indices are versioned in
  `reports/results/splits.json`.
- On CPU the neural candidates are exactly reproducible: the seed is now fixed **before** the model
  is built, and `tests/test_nn.py::test_initial_weights_depend_only_on_the_model_seed` and
  `::test_trained_weights_are_reproducible_with_the_same_seed` verify it. On GPU the CUDA
  reductions are not deterministic: the two seeded runs of the protocol gave M2 an exact match of
  0.8533 and 0.8364 (family macro-F1 0.6468 and 0.6866), so the largest difference is 0.008 in the
  fold-level exact match and 0.017 in the fold-level family macro-F1, 0.017 and 0.040 on the held-out
  fold, and 0.0001 and 0.0003 in the pooled out-of-fold metrics; the regenerated ablation varies by
  up to 0.0094 in family macro-F1 and 0.0112 in weight MAE. Both logs are versioned
  (`reports/results/logs/02_train_cv.jsonl` and `02_train_cv_run1.jsonl`; the ablation in
  `03_evaluate.jsonl`), so a clone can verify that evidence. The selection decision is robust (M2
  wins the criterion in both runs).
- The published bundle (`models/final/hierarchical_model.joblib`) is the one obtained in that
  versioned run and its metrics are the reported ones; it was trained before the seeding order was
  corrected, so its initialisation followed the global RNG state of the process and that artifact
  cannot be reproduced bit for bit from its initialisation.
- Exact library versions are pinned in `requirements.txt` and recorded in `models/final/metadata.json`
  and `reports/run_manifest.json`.
- Results may differ slightly on another machine or OS (thread scheduling, BLAS, library versions).

## Limitations

1. **Leakage by construction** — the GRD is derived from the inputs, so the metrics measure fidelity to
   the grouper, not prediction at admission.
2. **Long tail** — exact-match is 0.3200 for families with 1–4 examples versus 0.9180 for families with
   100 or more; 76 classes have a single example.
3. **Neonatal ambiguity** — 11 input vectors (126 rows, all age 0) map to more than one GRD because
   birth weight is missing.
4. **No external or temporal validation** — no discharge date and no second data source.
5. **MLP overfitting** — the training cross-entropy of M2 falls from 3.94 to 0.02 while the validation
   one rises to ~0.67: the model memorises the development folds. Explicit regularisation (more
   aggressive early stopping, larger `weight_decay`, augmentation) and a hyperparameter search were not
   explored.
6. **Small dataset for a neural model** — 14,561 rows (8,736 in the quick run, 11,651 in development)
   spread over 210 families and 526 GRDs; the class weights (∝ 1/√frequency) that would compensate for
   the imbalance exist but are disabled by default.
7. **GPU reproducibility is only numerical** — see *Reproducibility notes*: up to 0.017 in exact match
   and 0.040 in family macro-F1 on the held-out fold between the two seeded runs (0.008 and 0.017 per
   fold); CPU is exact since the seeding order was fixed, but the published bundle predates that fix.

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
(familia de 5 dígitos + severidad de 1 dígito) entrenado sobre 14.561 egresos. El modelo final **M2** es un
**MLP jerárquico en PyTorch** (trunk 6.231→256→128 con ReLU y dropout 0,2, cabeza de familia de 210
clases y cabeza de severidad de 3 clases condicionada al one-hot de la familia, regla de producto sobre las
top-5 familias con la máscara de los 526 pares válidos): en el fold de test (n = 2.910) alcanza
exact-match del GRD 0,8533, macro-F1 de familia 0,6468, macro-F1 de severidad 0,9156, macro-F1 combinado
0,5911 y MAE del Peso v31 0,0719, frente a 0,7818 / 0,4644 / 0,9096 / 0,4503 / 0,0885 del LightGBM
jerárquico M1 (cuyo bundle se conserva). **Advertencia de alcance:** el GRD se deriva de las variables de
entrada, así que el modelo reproduce el agrupador y no predice al ingreso; en GPU la reproducibilidad es
solo numérica (entre las dos corridas con la misma semilla, hasta 0,008 de exact-match y 0,017 de
macro-F1 de familia por fold, y 0,017 y 0,040 en el fold de test; la ablación regenerada varía hasta
0,0094 en macro-F1 de familia y 0,0112 en el MAE del peso), mientras que en CPU es exacta desde el
arreglo del orden de la siembra (el bundle publicado se entrenó antes de ese arreglo). Documentación en
`docs/model_card.md`, `docs/data_card.md` y `docs/adr/`.
