# platt-scaling-calibration

A minimal, runnable demonstration of Platt scaling — one of the simplest
techniques for calibrating binary classifiers.

## What this does and why

A model is **calibrated** when its confidence matches reality: among all
predictions made with probability 0.75, roughly 75% should actually be
positive. That property matters whenever probabilities drive decisions —
triaging patients for an expensive medical test, prioritizing fraud reviews,
setting bid prices. Modern models are frequently *over*confident: a model can
be 70% accurate while reporting 90% average confidence, and if you act on the
raw numbers you allocate resources badly.

**Platt scaling** fixes this with a two-parameter post-hoc correction:

1. Train your model as usual (here: an RBF-kernel SVM, which emits raw
   margins rather than probabilities).
2. Score a held-out calibration/validation set with the frozen model.
3. Fit a one-dimensional logistic regression that maps `score -> P(y=1)`,
   i.e. learn `sigma(a * score + b)`.
4. At inference time, pass every new raw score through that tiny logistic
   model to get a calibrated probability.

This repo runs the full pipeline on a synthetic dataset and quantifies the
improvement with a reliability diagram, Expected Calibration Error (ECE),
and the Brier score. A caveat reproduced faithfully: Platt scaling can be
unreliable when the calibration set is very small, since two parameters are
fit to whatever score-outcome pairs it sees.

## Code map

| File | Responsibility |
| --- | --- |
| `platt.py` | `PlattScaler` (1-D logistic regression over raw scores) plus calibration metrics: expected calibration error and Brier score. |
| `main.py` | End-to-end demo: synthesize data, train the SVM, fit Platt scaling on the calibration split, compare naive vs. calibrated probabilities on the test split, save `calibration_curves.png`. |
| `requirements.txt` | numpy, scikit-learn, matplotlib. |

## Architecture / data flow

```mermaid
flowchart LR
    D[synthetic dataset] --> TR[train split]
    D --> CA[calibration split]
    D --> TE[test split]
    TR --> M[RBF SVM]
    M -->|"decision_function"| SC[raw margins on calibration split]
    CA --> SC
    SC --> P["PlattScaler: sigma(a*s + b)"]
    M -->|raw margins| TE2[test margins]
    TE --> TE2
    TE2 -->|naive sigmoid| E[ECE / Brier / reliability diagram]
    TE2 -->|through PlattScaler| E
    E --> OUT[calibration_curves.png]
```

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Expected outcome: the naive `sigmoid(margin)` curve bows away from the
diagonal on the reliability diagram, while the Platt-scaled curve hugs it,
with clearly lower ECE and Brier score printed in the console table.

## Further reading

- Platt, *Probabilistic Outputs for Support Vector Machines* (1999) — the
  original method.
- scikit-learn's built-in equivalent: `CalibratedClassifierCV(method="sigmoid")`
  (https://scikit-learn.org/stable/modules/calibration.html).
