# ILI-AutoEval

Desktop application for pipeline integrity engineers working with ILI (In-Line Inspection) MFL data.

Two-phase workflow:
- **Phase 1** — Reference Validation: checks component type assignments using statistically derived thresholds + Random Forest
- **Phase 2** — Wall Thickness Assignment: validates WT using XGBoost + HMM smoother + SHAP explanations

## Setup

```bash
pip install -r requirements.txt
```

## Generate sample data (first time only)

```bash
python generate_sample_data.py
```

## Train models

```bash
python train_phase2.py --input data/raw/sample_pipeline.csv
```

## Launch app

```bash
python app.py
```

## Workflow

1. Load CSV → enter engineer ID → click **Run Phase 1**
2. Review Phase 1 flagged components — confirm or correct component types
3. When Phase 1 complete (all decisions saved): Phase 2 tab unlocks automatically
4. Click **Run Phase 2** — uses corrected component types from Phase 1
5. Review Phase 2 flagged pipes — confirm or correct WT assignments
6. Download results CSV from each tab

## Units

| Quantity | Unit |
|---|---|
| Lengths (log dist, joint length) | feet (ft) |
| Wall thickness | inches (in) |
| Velocity | ft/s |
| Magnetization (MAG) | kA/m (SI physics unit) |
| Yield strength (YS) | psi |
| Electrical resistivity (rho) | nΩ·m |
| Lift-off / LRC | inches (in) |

## Column name mapping

Edit `config.py` `COL_*` constants to match your CSV column headers:

```python
COL_LOG_DIST  = 'Log Dist'      # your column name for log distance (ft)
COL_TYPE      = 'Type'          # component type
COL_LENGTH    = 'pipe length'   # joint length (ft)
COL_WT_A      = 'WT_A'          # assigned wall thickness (in)
# ... etc.
```

## Calibrated thresholds

Saved to `data/models/calibrated_thresholds.json` after each training run.
View this file to see the derived thresholds and their derivation method.

Methods used:
- **Joint length fence**: Tukey far fence (Q3 + 3.0×IQR) per WT class
- **MAG tee threshold**: GMM 2-component decision boundary, mu+2.5σ fallback
- **Classifier threshold**: Precision-recall curve calibration at target precision 0.90

## Project structure

```
ili_autoeval/
  app.py                    ← entry point
  config.py                 ← all constants and column names
  generate_sample_data.py   ← creates 500-row test CSV
  train_phase2.py           ← training pipeline

  pipeline/
    phase1/
      calibrate.py          ← Tukey + GMM threshold derivation
      rules.py              ← R01–R07 engineering checks
      classifier.py         ← Random Forest component type classifier
    phase2/
      correction.py         ← velocity (LOWESS) + LRC correction
      features.py           ← feature engineering (28 features)
      cleanlab_check.py     ← noisy label detection
      model.py              ← XGBoost + SHAP + explanations
      hmm_smoother.py       ← Viterbi sequential smoother

  ui/
    main_window.py          ← root window, tab orchestration
    tab_phase1.py           ← Phase 1 review UI
    tab_phase2.py           ← Phase 2 review UI
    widgets.py              ← ProgressBar, StatusBar, FilteredTreeview,
                               ShapBarChart, DecisionPanel

  db/
    database.py             ← SQLite persistence (stdlib only)
```

## Adding Ollama later

Add `pipeline/ollama_layer.py`, then replace `generate_explanation()` calls
in `phase1/rules.py` and `phase2/model.py` with LLM-generated text.
