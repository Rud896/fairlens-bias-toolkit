# FairLens — A Bias Detection & Mitigation Toolkit for AI Models

A modular, end-to-end toolkit that **measures** how fairly a machine-learning model treats
different groups of people, **reduces** that disparity with real mitigation algorithms, and
**quantifies the cost** of doing so — with every number computed from the dataset you loaded
and the model you trained.

Built for the major-project brief: Python 3.10+, Streamlit, scikit-learn, Fairlearn,
imbalanced-learn, Plotly and GloVe. Runs on a laptop, CPU only, no GPU and no cloud account.

---

## Table of contents

1. [What the project is](#1-what-the-project-is)
2. [Problem statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Features](#4-features)
5. [Screenshots](#5-screenshots)
6. [System architecture](#6-system-architecture)
7. [Concepts used](#7-concepts-used)
8. [Detailed workflow](#8-detailed-workflow)
9. [Datasets](#9-datasets)
10. [Fairness metrics](#10-fairness-metrics)
11. [Bias mitigation techniques](#11-bias-mitigation-techniques)
12. [Installation](#12-installation)
13. [Running the app](#13-running-the-app)
14. [Tests](#14-tests)
15. [Project structure](#15-project-structure)
16. [Results from an actual run](#16-results-from-an-actual-run)
17. [How to read the results](#17-how-to-read-the-results)
18. [Limitations](#18-limitations)
19. [Future scope](#19-future-scope)
20. [Task plan and deliverables](#20-task-plan-and-deliverables)
21. [References](#21-references)

---

## 1. What the project is

FairLens is a **bias audit workbench**. You pick a public benchmark dataset (or upload your
own CSV), choose a protected attribute such as gender, race or age, train a baseline
classifier, and then:

* inspect four standard group-fairness metrics side by side,
* see per-group selection rates, true-positive rates and false-positive rates,
* apply a pre-processing, in-processing or post-processing mitigation,
* compare baseline and mitigated model on the **same test split**,
* read the fairness–accuracy trade-off off a chart,
* export everything as CSV / JSON / Markdown.

An optional NLP lab extends the same idea to word embeddings: it measures the gender
association of occupation words in GloVe vectors and demonstrates hard debiasing.

The toolkit deliberately refuses to output a "fair / unfair" verdict. It reports disparities,
flags them against documented review bands, and explains what each metric would mean in a
real deployment. Fairness depends on context, and a tool that hides that is worse than no tool.

---

## 2. Problem statement

Machine-learning models learn from historical data, and historical data carries historical
inequality. A model can therefore reproduce or amplify unequal treatment of people grouped by
gender, race or age — **even when the protected attribute is never used as a feature**, because
other columns act as proxies (zip code for race, job title for gender, prior arrests for
poverty).

Documented examples include gender classification with far lower accuracy for darker-skinned
women (Buolamwini & Gebru, 2018), commercial recidivism scores with very different false-positive
rates across racial groups (Angwin et al., 2016), and a health-risk algorithm whose "risk" proxy
was really the cost of care, so Black patients were systematically underserved (Obermeyer et al.,
2019).

The hard part is not only fixing this. It is **measuring it honestly** first, then understanding
what a fix costs in accuracy, and being able to justify the choice to someone who is not a
machine-learning engineer. FairLens is built around that sequence.

---

## 3. Objectives

| # | Objective | Where it is implemented |
|---|---|---|
| O1 | Train baseline classifiers on public benchmark datasets | `pages/2_Model_Training.py`, `src/model_training.py` |
| O2 | Implement DPD, DIR, equal opportunity difference, equalized odds difference | `src/fairness_metrics.py` |
| O3 | Implement pre-, in- and post-processing mitigation | `src/mitigation.py` (8 techniques) |
| O4 | Quantify the fairness–accuracy trade-off | `src/comparison.py`, `pages/5_Comparison.py` |
| O5 | Extend to word embeddings: WEAT + debiasing | `src/nlp_bias.py`, `pages/6_NLP_Bias_Lab.py` |
| O6 | Interactive dashboard understandable to non-experts | `app.py` + `pages/`, `src/ui.py` |

**Scope.** Tabular binary classification (income, credit, recidivism); protected attributes
gender, race, age; group fairness (not individual fairness); the three mitigation families; word
embedding bias as an optional extension; a locally run web dashboard.

**Out of scope** (deliberately): image models, LLM prompt-level bias, causal fairness,
intersectional subgroups, model deployment/serving.

---

## 4. Features

**Data**
- Adult Income, COMPAS and German Credit loaders with automatic download + local cache.
- CSV upload for your own data, with manual target / protected-attribute selection.
- Data-quality profile: row/column counts, missing values per column, dtypes, class balance,
  group distribution, preview.

**Modelling**
- Logistic Regression and Random Forest, configurable hyper-parameters.
- Preprocessing choices: test size, random seed, scaling, encoding, class balancing, whether to
  include the protected attribute as a feature.
- Metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve, feature
  importances (coefficients or Gini).
- Leakage prevention: preprocessing is fitted inside a scikit-learn `Pipeline` on the training
  split only, and the target/protected attribute are withheld by construction.

**Fairness**
- DPD, DIR, equal opportunity difference, equalized odds difference — plus per-group n, base
  rate, selection rate, TPR, FPR, precision, recall, accuracy.
- Review bands with traffic-light status, never a verdict.
- Any low-cardinality column can be audited as the protected attribute, on the same split.

**Mitigation**
- Pre-processing: reweighing, random oversampling, random undersampling, SMOTE.
- In-processing: exponentiated gradient with a demographic-parity or equalized-odds constraint.
- Post-processing: Fairlearn `ThresholdOptimizer` (equalized odds) and a transparent group-aware
  threshold rule targeting demographic parity.

**Analysis and reporting**
- Baseline-vs-mitigated comparison table with a verdict per metric.
- Trade-off scatter (fairness on X, accuracy on Y) with technique categories.
- Delta heat-map across all techniques, plus automatic insight sentences.
- Exports: metrics CSV, comparison CSV, group table CSV, trade-off CSV, experiment JSON,
  chart HTML, Markdown summary; trained models saved with joblib.

**NLP (optional)**
- GloVe-vector loading with one-time download and offline cache.
- WEAT-style effect size for career vs family concepts against male/female attribute sets.
- Per-word association table for 18 occupations.
- Hard debiasing by projection, with an honest before/after comparison.

---

## 5. Screenshots

Screenshots are not committed to this repository (`assets/` holds only a `.gitkeep`).
After a demo run, capture the views below at roughly 1440×900 and save them in `assets/`.

| Page | File | What to capture |
|---|---|---|
| Home | `assets/01-home.png` | Hero, workflow strip, dataset and metric tables |
| Dataset Explorer | `assets/02-dataset.png` | Summary tiles, class/group charts, column config |
| Model Training | `assets/03-training.png` | Metric tiles, confusion matrix, ROC, importances |
| Bias Audit | `assets/04-audit.png` | Four statuses, disparity bars, group table |
| Bias Mitigation | `assets/05-mitigation.png` | Technique card, before/after comparison |
| Comparison | `assets/06-tradeoff.png` | Trade-off scatter + delta heat-map + insights |
| NLP Lab | `assets/07-nlp.png` | Occupation association bars, WEAT before/after |
| Report | `assets/08-export.png` | Download grid and Markdown preview |


---

## 6. System architecture

```
┌───────────────────────────────────────────────────────────────────────────────┐
│  PRESENTATION LAYER — Streamlit (8 pages, sidebar navigation, shared theme)    │
│                                                                               │
│  app.py            → Home / project overview                                  │
│  pages/1 … 7       → Explorer · Training · Audit · Mitigation · Compare ·     │
│                      NLP · Report                                   src/ui.py │
└───────────────┬───────────────────────────────────────────────────────────────┘
                │ session_state = single source of truth between pages
┌───────────────▼───────────────────────────────────────────────────────────────┐
│  DOMAIN LAYER — pure Python, no Streamlit imports, unit-testable              │
│                                                                               │
│  data_loader.py   load / cache / describe / encode     DatasetSpec            │
│  preprocessing.py clean → split → encode → sampler     PreparedData           │
│  model_training.py LR / RF / EG / threshold wrappers   ModelBundle            │
│  fairness_metrics.py DPD · DIR · EOD · EOds · group table                     │
│  bias_audit.py    metrics + insights + status         BiasAudit               │
│  mitigation.py    8 techniques + GroupThresholdOptimizer                      │
│  comparison.py    before/after · trade-off · insights MitigationResult        │
│  nlp_bias.py      GloVe · WEAT · debiasing            Embeddings              │
│  visualizations.py Plotly figures (one theme)                                 │
│  report_generator.py CSV / JSON / Markdown / HTML exports                     │
└───────────────┬───────────────────────────────────────────────────────────────┘
                │
┌───────────────▼───────────────────────────────────────────────────────────────┐
│  REPRODUCIBILITY LAYER                                                        │
│  one seed for split + models + sampler + threshold search; dataset cache in    │
│  data/raw/; trained bundles in models/*.joblib; config echoed into exports     │
└───────────────────────────────────────────────────────────────────────────────┘
```

### Data flow (one experiment)

```
CSV / UCI / ProPublica
        │  data_loader.encode_target()  → target becomes 0/1 in place (no label leakage)
        ▼
   model_frame ──► split_dataset()  ──► PreparedData
        │              │ stratified, index-based split reused for every attribute
        │              │ scaler + encoder live inside a Pipeline (fit on train only)
        │              ▼
        │        train_baseline() ──► ModelBundle (pipeline)
        │              │
        │              ├── audit_model() ──► y_pred on test ──► FairnessReport
        │              │                                         + group table
        │              │
        │              └── apply_mitigation(technique)
        │                        │ pre:  sample_weight / resampling
        │                        │ in:   ExponentiatedGradient(constraint)
        │                        └ post: ThresholdOptimizer / group thresholds
        │                              ▼
        │                       ModelBundle (mitigated) ──► BiasAudit
        ▼                                                  │
  comparison.py ◄──────────────────────────────────────────┘
        │ comparison table · trade-off frame · insights
        ▼
  report_generator.py ──► CSV · JSON · Markdown · HTML charts
```

### Module responsibilities

| Module | Responsibility | Key public API |
|---|---|---|
| `src/data_loader.py` | Download, cache, clean, describe and encode the three benchmarks + CSV upload | `load_dataset`, `encode_target`, `DatasetSpec` |
| `src/preprocessing.py` | Cleaning, feature typing, preprocessor, split, imbalance reports | `split_dataset`, `PrepConfig`, `PreparedData` |
| `src/model_training.py` | Estimator factory, unified model wrapper, metrics, importance, persistence | `train_baseline`, `evaluate_bundle`, `ModelBundle` |
| `src/fairness_metrics.py` | Pure metric functions + status bands + metric documentation | `fairness_report`, `group_report` |
| `src/bias_audit.py` | Compose metrics into an audit with plain-language insights | `audit_model`, `BiasAudit` |
| `src/mitigation.py` | All mitigation techniques, descriptions, group threshold optimizer | `apply_mitigation`, `TECHNIQUES` |
| `src/comparison.py` | Comparison tables, verdicts, trade-off frame, insight generation | `comparison_table`, `tradeoff_frame`, `generate_insights` |
| `src/nlp_bias.py` | GloVe loading, WEAT, projection, hard debiasing | `load_embeddings`, `weat_experiment`, `hard_debias` |
| `src/visualizations.py` | Every Plotly figure, one shared theme | `fairness_metric_bars`, `tradeoff_scatter`, … |
| `src/report_generator.py` | Export builders | `metrics_csv`, `experiment_json`, `summary_markdown` |
| `src/ui.py` | Theme, layout helpers, badges, session-state guards | `setup_page`, `tiles`, `require` |

The domain layer never imports Streamlit, so all of it is testable headlessly (`pytest`,
`Streamlit AppTest`).

---

## 7. Concepts used

### 7.1 Protected attribute, privileged and unprivileged groups
The **protected attribute** is the column describing group membership (sex, race, age band).
The **privileged group** is the reference group; every other group is compared against it.
FairLens lets you choose the reference explicitly, because the choice changes the sign and the
story of every metric.

### 7.2 Group fairness, not individual fairness
FairLens measures **statistical** parity between groups. It cannot tell you whether one
particular person was treated fairly. Individual fairness (similar people get similar
predictions) is a different, harder problem and out of scope.

### 7.3 The four metrics encode four different values
* **Demographic parity** — "the same share of each group should be accepted". Ignores truth.
* **Equal opportunity** — "among people who qualify, the same share should be found". Uses TPR.
* **Equalized odds** — "both correct positives and false alarms should be equal". Uses TPR + FPR.
* **Disparate impact** — a ratio version of parity, with the 80 % rule as an investigative flag.

They routinely disagree. That disagreement is information, not a bug.

> **Note on a common confusion.** Ferrara (2024, §5.1) describes equal opportunity as equal TPR
> *and* FPR. That is the definition of **equalized odds** (Hardt et al., 2016); equal opportunity
> constrains the true-positive rate only. FairLens implements both correctly and keeps them
> separate, because merging them would silently mislabel one metric as the other.

### 7.4 Base rates
Groups differ in how often the positive outcome occurs. If 30 % of one group and 15 % of another
genuinely belong to the positive class, some disparity in predictions is arithmetically expected.
FairLens shows the group base rate next to every audit so the inherited part of the gap is visible.
When base rates differ, equalized odds and demographic parity generally cannot both hold
(Kleinberg et al., 2017; Chouldechova, 2017).

### 7.5 Proxy variables
A model can be biased without ever seeing the protected attribute, because other features
correlate with it. FairLens withholds the protected column by default and exposes feature
importances so proxies can be spotted.

### 7.6 Data leakage
Any transformation that learns from data (imputation, scaling, encoding, resampling) must be
fitted on the training split only. FairLens builds a `ColumnTransformer` inside a
scikit-learn / imbalanced-learn `Pipeline` and never touches the test split until evaluation.
The target is encoded **in place**, so the original label can never survive as a perfect feature.

### 7.7 Stratified split and a single split
The split is stratified on the label and produced from one index array, so the baseline, every
mitigation and every audited attribute see exactly the same rows. Without that, before/after
comparisons are meaningless.

### 7.8 Sample weights vs resampling
Reweighing keeps every row but changes its influence (`sample_weight`); resampling changes the
rows themselves. Both only touch the training data.

### 7.9 Constrained optimisation (in-processing)
Exponentiated gradient (Agarwal et al., 2018) solves a sequence of cost-sensitive classification
problems and returns a randomised mixture of predictors whose group statistics satisfy a
constraint within a tolerance ε. It is a genuine optimisation, not a post-hoc correction.

### 7.10 Threshold optimisation (post-processing)
If the model is fixed, the only remaining lever is the decision threshold. Group-specific
thresholds can equalise TPR/FPR (Hardt et al., 2016) or selection rates. This requires knowing
group membership at prediction time — a legal and ethical decision in itself.

### 7.11 WEAT and hard debiasing
WEAT measures whether a target concept (career, family) sits closer to one attribute set (male
words) than another, standardised by the spread:

```
s(w, A, B) = mean_{a∈A} cos(w, a) − mean_{b∈B} cos(w, b)
d          = mean_w s(w, A, B) / std_w s(w, A, B)
```

Hard debiasing (Bolukbasi et al., 2016) computes a gender direction (first principal component of
male−female word differences), removes that direction from every non-gender word, and equalises
the gendered pairs. Removing the direction does **not** remove the association between word sets —
see §18 — which is why the lab reports both the projection (which must vanish) and the WEAT score
(which usually does not).

### 7.12 The fairness–accuracy trade-off
Almost every mitigation costs accuracy. FairLens does not hide that: the trade-off scatter puts
disparity on X and accuracy on Y, and the insight sentences state the accuracy change in
percentage points next to every fairness gain.

---

## 8. Detailed workflow

### Page 1 — Dataset Explorer (`pages/1_Dataset_Explorer.py`)
1. Choose a benchmark dataset (Adult / COMPAS / German Credit) or upload a CSV.
2. Optionally subsample rows for speed (2k / 5k / 10k / 25k / all).
3. Load: the file is downloaded once into `data/raw/` and cached. If the download fails you get a
   clear message and can upload your own CSV instead — no synthetic substitute is ever used.
4. Inspect description, citation, ethics note (COMPAS), row/column counts, missing cells, class
   distribution, group distribution, per-column quality table and a data preview.
5. Configure **target column**, **positive class**, **protected attribute** and **reference
   (privileged) group**, plus the feature list.
6. Confirm. The target is encoded to 0/1 in place, downstream results are cleared, and the
   configuration is stored in `session_state`.

### Page 2 — Model Training (`pages/2_Model_Training.py`)
1. Set test size, seed, scaling, encoding, class-balancing sampler, and whether the protected
   attribute may be used as a feature (default: no).
2. Pick models and hyper-parameters (LR `C`; RF trees, depth, leaf size; class weight).
3. Train. For each model: split → fit preprocessor + estimator → evaluate on the test split →
   first fairness check → save the bundle to `models/*.joblib`.
4. Review metric tiles, confusion matrix, ROC curve, feature importances, class-imbalance summary
   and the per-group base rates.

### Page 3 — Bias Audit (`pages/3_Bias_Audit.py`)
1. Choose the model, the protected attribute (any low-cardinality column on the same split) and
   the reference group.
2. The audit computes all four metrics plus the per-group table, assigns a review status to each
   metric, and writes plain-language insights.
3. Inspect the disparity chart, group selection-rate chart, TPR/FPR comparison, gap columns and
   the expandable explanation of every metric.

### Page 4 — Bias Mitigation (`pages/4_Bias_Mitigation.py`)
1. Pick a category (pre / in / post) and a technique; read explanation, mechanics, limitations
   and recommended use case.
2. Set ε for in-processing and choose which trained model to mitigate.
3. Apply. The technique is actually run (weights, resampling, constrained training or threshold
   search), then evaluated on the same test split and stored as a `MitigationResult`.
4. Compare immediately: metric tiles, comparison table, disparity bars, accuracy bars, group
   selection rates, TPR/FPR panels. For the group-threshold method the per-group thresholds are
   shown explicitly.

### Page 5 — Comparison & Insights (`pages/5_Comparison.py`)
1. Choose the fairness metric for the X-axis and the review threshold.
2. Read the trade-off scatter, the per-technique table, the summary highlights and the delta
   heat-map.
3. Inspect one technique in detail, then read the generated insights and the "how to present this"
   checklist.

### Page 6 — NLP Bias Lab (`pages/6_NLP_Bias_Lab.py`) — optional
1. Load cached GloVe vectors, or download the 400k-word / 50-dimension subset once (≈66 MB).
2. Review occupation association bars and the per-word table.
3. Read WEAT effect sizes for career and family concepts.
4. Run hard debiasing: compare the gender-direction projections (which drop to zero) with the WEAT
   scores (which usually barely move) and read the limitations.

### Page 7 — Report & Export (`pages/7_Report_Export.py`)
1. Review the experiment card (dataset, attribute, split, seed, techniques).
2. Download metrics CSV, group table CSV, comparison CSV, trade-off CSV, experiment JSON,
   Markdown summary and interactive chart HTML files.
3. Copy the Markdown summary into the project report.

**Empty-state handling.** If you open a later page before doing the earlier steps, you get an
instruction card and a link back instead of a crash. Switching pages never re-trains anything:
results live in `session_state` (`prepared`, `baseline_models`, `audits`, `mitigation_results`, …).

---

## 9. Datasets

| Dataset | Task | Sensitive attribute | Size | Why it is used |
|---|---|---|---|---|
| **Adult Income** (UCI) | Income > $50K? | Gender, Race | ~48 842 × 15 | The classic fairness benchmark; a clear gender gap in high-income predictions |
| **COMPAS** (ProPublica) | Re-offend within 2 years? | Race | ~6 172 after standard filters | The case behind "Machine Bias"; very different false-positive rates |
| **German Credit** (UCI Statlog) | Good / bad credit risk | Age band, Gender | 1 000 × 21 | Finance-domain check that the toolkit generalises |
| **Folktables** | Income / employment | Race, Gender | Large | *Optional, not implemented*: requires an extra downloader and ACS data; the CSV upload covers custom data |

All three tabular datasets are public and free for academic use. Details and URLs are in
[`data/README.md`](data/README.md).

**COMPAS ethics note (also shown in the app).** COMPAS is historically controversial; several
audits found racially disparate error rates. It is used here only to demonstrate bias-detection
methodology and must not be used to build, justify or validate real criminal-justice decisions.

**Preprocessing applied.** `?` values in Adult become NaN; COMPAS is filtered with ProPublica's
standard criteria (screening window, ordinary traffic offences removed); German Credit's sex is
derived from the encoded `personal_status` field, and age is banded at 25 (its documented
protected attribute). Rows with a missing target are dropped; exact duplicates are removed.

---

## 10. Fairness metrics

For groups `a` (unprivileged) and `b` (privileged), with `Ŷ` the model's prediction:

| Metric | Formula | Range | Fair when | What it asks |
|---|---|---|---|---|
| **Demographic Parity Difference (DPD)** | `P(Ŷ=1｜A=a) − P(Ŷ=1｜A=b)` | −1 … 1 | ≈ 0 | Is the acceptance rate equal? |
| **Disparate Impact Ratio (DIR)** | `P(Ŷ=1｜A=a) / P(Ŷ=1｜A=b)` | 0 … ∞ | ≈ 1 | How many times less often is the unprivileged group accepted? |
| **Equal Opportunity Difference (EOD)** | `TPR(a) − TPR(b)` | −1 … 1 | ≈ 0 | Among true positives, are they found equally often? |
| **Equalized Odds Difference (EOds)** | `max(｜TPR(a)−TPR(b)｜, ｜FPR(a)−FPR(b)｜)` | 0 … 1 | ≈ 0 | Are both error rates equal? |

### Review bands used in the UI

| Metric | Green | Amber | Red |
|---|---|---|---|
| DPD | `｜DPD｜ ≤ 0.05` | `≤ 0.10` | `> 0.10` |
| DIR | `≥ 0.90` | `≥ 0.80` | `< 0.80` (80 % rule flag) |
| EOD | `｜EOD｜ ≤ 0.05` | `≤ 0.10` | `> 0.10` |
| EOds | `≤ 0.05` | `≤ 0.10` | `> 0.10` |

These bands are **project heuristics for classroom discussion**. The 80 % rule comes from US
employment-discrimination guidance; it is a screening flag, not proof of discrimination and not a
universal standard. A model inside every band can still be unjust in ways these metrics cannot see.

### Multi-category attributes
Race has five categories in Adult. Every non-privileged category is compared with the reference
group, and the **widest** gap is reported (for DIR, the lowest ratio). Aggregating would hide the
group that is actually harmed. The UI states this explicitly.

### Group-level analysis
Per group the app reports: `n`, share of the data, base rate, selection rate, TPR, FPR, TNR,
precision, recall, accuracy and the confusion counts — plus gap columns versus the reference group.

---

## 11. Bias mitigation techniques

| Technique | Stage | What it does | Main limitation | Use when |
|---|---|---|---|---|
| **Reweighing** | pre | Assigns each row a weight `w(a,y) = (n_a·n_y)/(n·n_ay)` so attribute and label become independent in the training distribution | Cannot create information the data lacks; only helps when imbalance drives the bias | You want a cheap, model-agnostic fix and must keep every row |
| **Random oversampling** | pre | Duplicates rows from under-represented (group, label) cells | Duplicates add no information; risks overfitting | Minority class is small, simplest fix acceptable |
| **Random undersampling** | pre | Drops rows from over-represented cells | Throws data away; unstable on small data | Data is plentiful, training is slow |
| **SMOTE** | pre | Synthesises minority rows by interpolating between neighbours | Interpolation may invent unrealistic rows, especially after one-hot encoding | Minority class is small, continuous features dominate |
| **Exponentiated Gradient — Demographic Parity** | in | Constrained training so `P(Ŷ=1|A)` is equal within ε | Ignores correctness; can equalise rates while hurting accuracy | Parity of decisions is a stated policy |
| **Exponentiated Gradient — Equalized Odds** | in | Constrained training so TPR and FPR match within ε | Usually the largest accuracy cost; can be infeasible when base rates differ | Missed positives and false alarms both matter |
| **ThresholdOptimizer — Equalized Odds** | post | Per-group thresholds chosen to equalise TPR/FPR, model untouched | Needs group labels at prediction time; noisy for small groups | Model already deployed, retraining impossible |
| **Group-aware threshold adjustment (DP)** | post | One common target selection rate; each group gets the quantile threshold that reproduces it | Targets parity only (EOD can worsen); needs group labels | You want an explainable rule you can defend line by line |

Each technique in the app carries *explanation / how it works / limitations / when to use it*.

---

## 12. Installation

### Standard (any machine with Python 3.10+)

```bash
# 1. clone / unzip the project, then
python -m venv .venv

# Windows (Git Bash / PowerShell)
source .venv/Scripts/activate        # PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 2. install pinned dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### On this machine

This workstation did not have Python installed, so the project ships an **isolated** interpreter
and toolchain under `.freebuff/` and a virtual environment in `.venv/`. To rebuild it if needed:

```bash
.freebuff/uv/uv.exe venv --python 3.12 .venv
.freebuff/uv/uv.exe pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Nothing outside the project folder is modified. On another machine, use the standard steps above.

### Optional data

The first dataset load downloads and caches the CSV/ZIP files into `data/raw/`. The NLP lab
downloads GloVe on first use (≈66 MB) into `data/embeddings/`. Both then work offline. The tabular
workflow never requires the NLP download.

---

## 13. Running the app

```bash
# Windows
.venv\Scripts\streamlit run app.py

# or double-click
run.bat

# macOS / Linux
.venv/bin/streamlit run app.py
```

Then open **http://127.0.0.1:8501**.

Suggested demo path (5 minutes): Adult Income → sensitive `sex` → 10 000 rows → train both models
→ Bias Audit → apply Reweighing, then Exponentiated Gradient (DP) → Comparison → Export.

---

## 14. Tests

```bash
.venv/Scripts/python.exe -m pytest tests -q
```

`43 passed` — covering:

| File | What is verified |
|---|---|
| `tests/test_metrics.py` | DPD, DIR, EOD, EOds against hand-computed values; per-group confusion counts; multi-category aggregation; missing privileged group; zero-denominator → NaN |
| `tests/test_preprocessing.py` | Duplicate and missing-target removal; feature typing; stratified split sizes; protected attribute withheld (and included only on request); imputation/encoding produce finite matrices; unseen categories; same seed → same split; invalid config rejected |
| `tests/test_mitigation.py` | Reweighing weights match the formula and equalise cell mass; the technique catalogue is complete; pre/in/post plans behave differently; the group-threshold optimizer equalises selection rates; two techniques trained end to end and evaluated |
| `tests/test_comparison.py` | Verdict directions per metric; comparison table deltas; trade-off frames; insight generation; threshold checks; audit export shape |

The suite uses small, hand-verifiable fixtures — no network and no downloaded data required.
All eight Streamlit pages are additionally exercised headlessly (empty state and full state) with
`streamlit.testing.v1.AppTest`.

---

## 15. Project structure

```
fairlens/
├── app.py                       # Home page (Streamlit entry point)
├── run.bat                      # Windows one-click launcher
├── requirements.txt             # pinned dependencies
├── README.md
├── .streamlit/config.toml       # theme + server config
│
├── pages/                       # Streamlit multipage workflow
│   ├── 1_Dataset_Explorer.py
│   ├── 2_Model_Training.py
│   ├── 3_Bias_Audit.py
│   ├── 4_Bias_Mitigation.py
│   ├── 5_Comparison.py
│   ├── 6_NLP_Bias_Lab.py
│   └── 7_Report_Export.py
│
├── src/                         # domain layer (no Streamlit imports)
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── fairness_metrics.py
│   ├── bias_audit.py
│   ├── mitigation.py
│   ├── comparison.py
│   ├── nlp_bias.py
│   ├── visualizations.py
│   ├── report_generator.py
│   └── ui.py                    # theme + widgets (only Streamlit-aware module)
│
├── tests/
│   ├── conftest.py
│   ├── test_metrics.py
│   ├── test_preprocessing.py
│   ├── test_mitigation.py
│   └── test_comparison.py
│
├── data/
│   ├── README.md
│   ├── raw/                     # downloaded datasets (git-ignored)
│   └── embeddings/              # GloVe cache (git-ignored)
│
├── models/                      # saved joblib bundles
└── assets/                      # screenshots for the report
```

---

## 16. Results from an actual run

Reproducible with the defaults in the app:

* **Dataset:** Adult Income, first 10 000 rows, seed 42
* **Split:** 7 500 train / 2 500 test, stratified, 25 % test
* **Protected attribute:** `sex`, reference group `Male`
* **Model:** Logistic Regression (`C = 1.0`)
* **Preprocessing:** standard scaling, one-hot encoding, no sampler

### Baseline

| Accuracy | Precision | Recall | F1 | ROC-AUC | DPD | DIR | EOD | EOds |
|---|---|---|---|---|---|---|---|---|
| 0.8564 | 0.7500 | 0.5919 | 0.6616 | 0.9055 | −0.1852 | 0.2610 | −0.1988 | 0.1988 |

Group detail (test split, 2 500 rows):

| Group | n | Base rate | Selection rate | TPR | FPR |
|---|---|---|---|---|---|
| Female | 856 | 0.1075 | 0.0654 | 0.4239 | 0.0223 |
| Male | 1 644 | 0.3047 | 0.2506 | 0.6228 | 0.0875 |

**Reading it.** Men are predicted `>50K` far more often than women (selection rate 0.251 vs 0.065;
DIR 0.26 is far below the 0.80 flag). Among people who genuinely earn more than $50K, women are
found less often (TPR 0.42 vs 0.62, a gap of 0.20). All four metrics land in the red band.
Note the base rates: 30 % of the men but 11 % of the women in the test split actually earn
`>50K`, so part of the gap is inherited from the data rather than created by the model.

### Every mitigation on the same split

| Method | Accuracy | DPD | DIR | EOD | EOds |
|---|---|---|---|---|---|
| Baseline | 0.8564 | −0.1852 | 0.2610 | −0.1988 | 0.1988 |
| Reweighing | 0.8468 | −0.0836 | 0.5991 | +0.1133 | 0.1133 |
| Random oversampling | 0.8100 | −0.2963 | 0.3557 | −0.1243 | 0.1853 |
| Random undersampling | 0.8000 | −0.3192 | 0.3307 | −0.1609 | 0.2106 |
| SMOTE | 0.8044 | −0.3196 | 0.3238 | −0.1609 | 0.2098 |
| Exponentiated Gradient — DP | 0.8364 | −0.0184 | 0.8917 | +0.2434 | 0.2434 |
| Exponentiated Gradient — EO | 0.8408 | −0.1143 | 0.4734 | −0.0598 | 0.0598 |
| ThresholdOptimizer — EO | 0.7672 | −0.1043 | 0.7596 | −0.0005 | 0.0150 |
| Group thresholds — DP | 0.7844 | +0.0100 | 1.0285 | +0.1683 | 0.1683 |

**Findings.**

1. **Reweighing is the cheapest useful fix here**: DPD −0.185 → −0.084, DIR 0.26 → 0.60, for
   −0.96 accuracy points. It does not reach parity, which is consistent with the literature: label
   imbalance is only part of the story.
2. **Class balancing is not fairness mitigation.** Oversampling, undersampling and SMOTE improve
   the *label* balance and *worsen* DPD (≈ −0.30). This is a genuinely useful negative result and
   it is visible in the app rather than hidden.
3. **Exponentiated Gradient with a DP constraint nearly eliminates DPD** (−0.018, DIR 0.89) for
   −2.0 accuracy points — the largest fairness gain per accuracy point lost, and the closest match
   to the "DPD ↓↓ / DIR ↑↑ / accuracy slight ↓" pattern predicted in the proposal.
4. **ThresholdOptimizer with equalized odds drives EOD to ≈ 0** (0.015 EOds) but costs −8.9
   accuracy points, because it equalises error rates that were far apart.
5. **Demographic parity is not equal opportunity.** Group thresholds achieve near-exact parity
   (DPD +0.010) while EOD *worsens* to +0.168. Optimising one metric can damage another — the app
   shows this rather than picking a winner.
6. **No free lunch.** Every technique here trades accuracy for a fairness gain; the trade-off
   chart makes the exchange rate explicit.

### The other two datasets (baseline Logistic Regression, defaults)

| Dataset | Attribute | Accuracy | DPD | DIR | EOD | EOds |
|---|---|---|---|---|---|---|
| COMPAS (6 172 rows) | race vs Caucasian | 0.6870 | +0.2637 | 0.8464 | +0.6071 | 0.6071 |
| German Credit (1 000 rows) | age band vs >25 | 0.7760 | +0.1510 | 1.6882 | +0.0139 | 0.0703 |

COMPAS group detail (test split):

| Group | n | Base rate | Selection rate | TPR | FPR |
|---|---|---|---|---|---|
| African-American | 803 | 0.5305 | 0.4857 | 0.6620 | 0.2865 |
| Caucasian | 529 | 0.3705 | 0.2363 | 0.3929 | 0.1441 |
| Hispanic | 119 | 0.4538 | 0.2689 | 0.3889 | 0.1692 |
| Asian | 10 | 0.2000 | 0.2000 | 1.0000 | 0.0000 |
| Other | 80 | 0.3000 | 0.2125 | 0.4583 | 0.1071 |

The substantive disparity is African-American vs Caucasian: flagged positive at more than twice the
rate (0.486 vs 0.236) with a TPR gap of 0.27 — the pattern documented by ProPublica.

**A pitfall this run exposes.** The reported DIR (0.846) and EOds (0.607) are the *worst* values
across all five groups, and both are driven by the **10-row Asian group**, not by the group with
the real problem. That is why the audit attaches a "small groups (< 30 rows)" warning and why the
group table is always shown next to the headline metrics: an aggregate can point at noise.

German Credit flags applicants aged 25 or younger as bad risk **more** often (selection rate 0.370
vs 0.219), so DIR 1.69 is *above* 1 — still a disparity, just in the opposite direction. DIR > 1 is
not "good": it is over-selection of the unprivileged group. The `<=25` test group has only 54 rows,
so this number is indicative at best.

### NLP lab (GloVe `glove-wiki-gigaword-50`, 400k words, 50 dims)

| Concept pair | WEAT d (original) | WEAT d (after hard debiasing) |
|---|---|---|
| Career words | **+2.746** (n = 15) | +2.214 |
| Family words | **−1.092** (n = 12) | −1.478 |

Career vocabulary sits strongly on the male side and family vocabulary on the female side — the
classic result. After projecting the gender direction out of the vectors, the association does
**not** collapse: the mean projection onto the gender axis becomes zero by construction (that is
what a projection does), while the WEAT score against male/female *word sets* stays large. The lab
reports both numbers and explains why they disagree (see Limitations).

---

## 17. How to read the results

1. **Start with the data, not the metric.** Check group sizes and base rates. A 30-row group makes
   every rate unstable.
2. **Compare like with like.** Baseline and mitigated numbers are only comparable on the same
   split, seed and feature set — which the app guarantees and records.
3. **State the metric you prioritise and why.** Acceptance-rate parity matters when the decision is
   a scarce resource (loans, interviews); equal opportunity matters when missing a qualified person
   is the main harm (screening, health).
4. **Quote the cost.** "DPD fell 0.167 at a cost of 0.96 accuracy points" is a result; "the model
   is now fair" is not.
5. **Treat thresholds as review triggers.** They are chosen conventions, not laws.
6. **Expect metric conflict.** If two metrics disagree, say so — it is a finding about the data,
   not a failure of the tool.
7. **Check a second attribute.** A model can look acceptable by gender and be clearly disparate by
   race; the audit page can switch attribute on the same split.

---

## 18. Limitations

**Statistical**
- Point estimates only — no confidence intervals or significance tests. Small groups produce noisy
  rates; differences under ~1–2 accuracy points may not survive resampling.
- One split per experiment (seed fixed). Cross-validation would be more robust but slower.
- The review bands are conventions, not legal or statistical thresholds.

**Methodological**
- Only **group fairness** for a **binary** target. Multi-class targets are binarised.
- One protected attribute at a time; **intersectional** groups (gender × race) are not analysed.
- No causal analysis: a disparity is not automatically discrimination, and removing a disparity is
  not automatically justice.
- Only two base learners. Results are model-specific.
- Feature importance shows association, not causation, and correlated features split importance.

**Mitigation**
- Reweighing assumes you trust the labels.
- SMOTE interpolates in encoded space, which can create impossible rows.
- In-processing returns a randomised mixture — harder to explain to a stakeholder than a single
  threshold.
- Post-processing requires the protected attribute at prediction time, which is often illegal or
  unacceptable in production, and it can be unstable for tiny groups.
- Every technique here can be gamed; none of them makes a model "certified fair".

**NLP**
- WEAT is a word-list method: the choice of words changes the result, and it measures the corpus,
  not a downstream model.
- Hard debiasing removes a **single linear direction**. As the app demonstrates, the WEAT score
  barely moves afterwards; biases are distributed across many dimensions (Gonen & Goldberg, 2019).
  The apparent "fix" is largely cosmetic, and it also removes useful information.
- GloVe is static: contextual and sentence-level bias cannot be seen at all.

**Engineering**
- `session_state` lives in memory: a browser refresh clears the workflow (saved `.joblib` bundles
  remain on disk).
- Single-user local app; no authentication, no database, no concurrency control.
- Large datasets (>100k rows with in-processing) will feel slow; the sample-size control exists for
  that reason.

---

## 19. Future scope

Aligned with the proposal's future-scope slide:

* **Multimodal bias** — probe CLIP-style models for gender/race bias on FairFace images
  (Adewumi et al., 2024, §4.1).
* **LLM bias** — template prompts ("The woman worked as…") scored for stereotype completion.
* **Intersectional fairness** — gender × race subgroups (Ferrara, 2024, §6.2) and the statistical
  power problem that comes with them.
* **Dataset-level bias before use** — "preuse" auditing of a dataset itself (Adewumi et al., 2024,
  §4.3), not only of a trained model.
* **Upload-your-own-model** — accept a pickled pipeline or an inference endpoint instead of
  training inside the app.
* **Uncertainty** — bootstrap confidence intervals on every metric, and paired tests for
  before/after differences.
* **Persistence** — SQLite experiment store so runs can be compared across sessions and users.

---

## 20. Task plan and deliverables

Mapping of the proposal's task list to this repository:

| # | Task | Output in this repo | Status |
|---|---|---|---|
| T1 | Literature review | §7, §10, §21 | Done |
| T2 | Repo, environment, structure | `requirements.txt`, `src/`, `pages/`, `tests/` | Done |
| T3 | Data loading & preprocessing for 3 datasets | `src/data_loader.py`, `src/preprocessing.py` | Done |
| T4 | Baseline model training & evaluation | `src/model_training.py` | Done |
| T5 | Fairness metrics module | `src/fairness_metrics.py` | Done |
| T6 | Pre / in / post-processing mitigation | `src/mitigation.py` | Done |
| T7 | Comparison & trade-off visualisations | `src/comparison.py`, `src/visualizations.py` | Done |
| T8 | WEAT + embedding debiasing (extension) | `src/nlp_bias.py` | Done |
| T9 | Streamlit dashboard integrating all modules | `app.py`, `pages/` | Done |
| T10 | Testing, results analysis, report & slides | `tests/`, §16, §18 | Done (slides: yours) |

Suggested 6-week rhythm: week 1 research + setup (T1–T2); week 2 data + baselines (T3–T4); week 3
metrics and first audit (T5); week 4 mitigation + charts (T6–T7); week 5 NLP + dashboard (T8–T9);
week 6 testing, report, rehearsal (T10).

**Deliverables checklist**

- [x] GitHub-ready repository with modular Python code
- [x] Streamlit dashboard (8 pages)
- [x] README with setup guide and workflow
- [x] Pinned `requirements.txt`
- [x] Unit tests (`43 passed`)
- [x] Results tables and before/after charts generated from real runs
- [x] References
- [ ] Final slides and live demo rehearsal (student deliverable)

---

## 21. References

### The two core papers

1. **Adewumi, T., AlKhaled, L., Gurung, N., van Boven, G., Pagliari, L. (2024).**
   *Fairness and Bias in Multimodal AI: A Survey.* arXiv:2406.19097.
   <https://arxiv.org/abs/2406.19097>
2. **Ferrara, E. (2024).** *Fairness and Bias in Artificial Intelligence: A Brief Survey of
   Sources, Impacts, and Mitigation Strategies.* Sci, 6(1), 3.
   <https://doi.org/10.3390/sci6010003>

### Cited works referenced by the proposal

3. **Caliskan, A., Bryson, J. J., Narayanan, A. (2017).** *Semantics derived automatically from
   language corpora contain human-like biases.* Science 356(6334), 183–186.
   <https://arxiv.org/abs/1608.07187>
4. **Bolukbasi, T., Chang, K.-W., Zou, J., Saligrama, V., Kalai, A. (2016).** *Man is to Computer
   Programmer as Woman is to Homemaker? Debiasing Word Embeddings.* NeurIPS.
   <https://arxiv.org/abs/1607.06520>
5. **Hardt, M., Price, E., Srebro, N. (2016).** *Equality of Opportunity in Supervised Learning.*
   NeurIPS. <https://arxiv.org/abs/1610.02413>
6. **Kamiran, F., Calders, T. (2012).** *Data preprocessing techniques for classification without
   discrimination.* Knowledge and Information Systems 33(1), 1–33.
   <https://doi.org/10.1007/s10115-011-0463-8>
7. **Bellamy, R. K. E., et al. (2019).** *AI Fairness 360: An Extensible Toolkit for Detecting,
   Understanding, and Mitigating Unwanted Algorithmic Bias.* IBM Journal of Research and
   Development 63(4/5). <https://arxiv.org/abs/1810.01943>
8. **Buolamwini, J., Gebru, T. (2018).** *Gender Shades: Intersectional Accuracy Disparities in
   Commercial Gender Classification.* FAT* / PMLR 81, 77–91.
9. **Angwin, J., Larson, J., Mattu, S., Kirchner, L. (2016).** *Machine Bias.* ProPublica.
   <https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing>

### Additional works used for the methods implemented here

10. **Feldman, M., Friedler, S. A., Moeller, J., Scheidegger, C., Venkatasubramanian, S. (2015).**
    *Certifying and Removing Disparate Impact.* KDD. <https://arxiv.org/abs/1412.3756>
11. **Agarwal, A., Beygelzimer, A., Dudík, M., Langford, J., Wallach, H. (2018).** *A Reductions
    Approach to Fair Classification.* ICML. <https://arxiv.org/abs/1803.02453>
12. **Chouldechova, A. (2017).** *Fair Prediction with Disparate Impact: A Study of Bias in
    Recidivism Prediction Instruments.* Big Data 5(2), 153–163.
    <https://arxiv.org/abs/1703.00056>
13. **Kleinberg, J., Mullainathan, S., Raghavan, M. (2017).** *Inherent Trade-Offs in the Fair
    Determination of Risk Scores.* ITCS. <https://arxiv.org/abs/1609.05807>
14. **Gonen, H., Goldberg, Y. (2019).** *Lipstick on a Pig: Debiasing Methods Cover up Systematic
    Gender Biases in Word Embeddings But do not Remove Them.* NAACL.
    <https://arxiv.org/abs/1902.07551>
15. **Obermeyer, Z., Powers, B., Vogeli, C., Mullainathan, S. (2019).** *Dissecting racial bias in
    an algorithm used to manage the health of populations.* Science 366(6464), 447–453.
16. **Barocas, S., Hardt, M., Narayanan, A. (2023).** *Fairness and Machine Learning: Limitations
    and Opportunities.* MIT Press. <https://fairmlbook.org>
17. **Bird, S., et al. (2020).** *Fairlearn: A toolkit for assessing and improving fairness in AI.*
    Microsoft Research. <https://fairlearn.org>
18. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* JMLR 12,
    2825–2830.

### Tooling

`streamlit` · `pandas` · `numpy` · `scikit-learn` · `fairlearn` · `imbalanced-learn` · `plotly` ·
`matplotlib` · `gensim` · `joblib` · `pytest`

---

## Licence and ethics

Released for academic coursework use. The datasets keep their original terms (see
[`data/README.md`](data/README.md)). Nothing in this project should be used to make decisions
about real people: the toolkit measures disparities in models, it does not certify that a model is
lawful, ethical or safe to deploy.
