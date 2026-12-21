# Case Study 56: Hiring Model Fairness Audit

## Deliverables
| File | What it is |
|---|---|
| `deliverables/Solution_Report.pdf` | 10-page solution report (required) |
| `deliverables/Presentation.pptx` | 12-slide deck with speaker notes (required) |
| `notebooks/Hiring_Fairness_Audit.ipynb` | Model building + fairness audit, already executed |
| `notebooks/Explained_Step_by_Step.ipynb` | Plain-language walkthrough of the whole project (run locally) |
| `notebooks/Explained_Step_by_Step_Colab.ipynb` | Same walkthrough, self-contained: upload to Google Colab and Run all |
| `app/streamlit_app.py` | Interactive demo (7 pages) |

## Run it
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/train.py                 # trains all models -> models/artifacts.joblib
.venv/bin/streamlit run app/streamlit_app.py  # opens http://localhost:8501
.venv/bin/jupyter notebook notebooks/         # optional: open the notebook
```

## Code map
- `src/simulate.py`: simulated applicants (no dataset supplied); all assumptions are named constants
- `src/fairness.py`: group metrics, demographic parity, equal opportunity, reweighing, acceptance criteria
- `src/train.py`: baseline model and 4 mitigation steps (logistic regression + fairlearn constraint)
- `src/make_notebook.py`: regenerates and executes the notebook
- `src/make_explainer_notebook.py`: builds the step-by-step notebooks (`--colab` for the Colab version)
- `src/data.py`, `src/charts.py`, `src/report.py`, `src/deck.py`: illustrative numbers, charts, PDF and PPTX
