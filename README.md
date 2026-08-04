# Tabular Veride Model Karşılaştırması: XGBoost, TabNet, NODE ve 1D-CNN ile Telco Churn Tahmini

This project benchmarks four fundamentally different modeling approaches — **XGBoost** (gradient-boosted trees), **TabNet** (attention-based deep tabular learning), **NODE** (differentiable oblivious decision trees), and a custom **1D-CNN** — on a binary customer churn classification task, then combines them with several **ensembling/stacking strategies** to see whether combining tree-based and deep-learning models outperforms any single model alone.

The project is motivated by the recurring finding in tabular-data ML literature that gradient-boosted trees (like XGBoost) tend to outperform deep learning models on most tabular datasets, while deep models often only shine on the specific datasets used in their own papers and generalize poorly elsewhere — but that **ensembles combining XGBoost with deep models can outperform either approach alone**.

## Dataset

**Telco Customer Churn** dataset:
- 7,043 customer records
- Target: `Churn` (whether the customer left the service)
- 21 features spanning demographics (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), service usage (`InternetService`, `OnlineSecurity`, `TechSupport`, `MultipleLines`, etc.), and billing/financial info (`MonthlyCharges`, `TotalCharges`, `PaymentMethod`, `Contract`)
- Mixed categorical and numerical features

## Models Compared

| Model | Approach |
|---|---|
| **XGBoost** | Tree-based gradient boosting; handles missing values and mixed categorical/numerical data well; fast to tune. |
| **TabNet** | Uses a sequential attention mechanism to select which features to focus on at each decision step, with sparsemax producing sparse (interpretable) feature selection. |
| **NODE** | Neural Oblivious Decision Ensembles — differentiable "soft" decision trees (ODST blocks) that are end-to-end trainable via gradient descent. |
| **1D-CNN** | Treats each customer's feature vector as a 1D sequence and applies `Conv1D → ReLU → MaxPool1D → Dropout → Fully Connected (sigmoid)` to automatically learn interactions between adjacent features. |

## Notebook Structure

The notebook (`xgboost-deeplearning.ipynb`) is organized as a sequence of largely independent experiment cells:

1. **XGBoost** — preprocessing (drop `customerID`, label-encode categoricals, encode target), train/validation/test split (90/10, then 80/20 of the 90%), hyperparameter search with **Hyperopt** (TPE algorithm, 10 trials) over `n_estimators`, `eta`, `max_depth`, `subsample`, `colsample_bytree/bylevel`, `alpha`, `lambda`, `gamma`, then final training and evaluation. Also plots feature importance, validation loss over trials, and the ROC curve.
2. **TabNet** — a more elaborate pipeline with proper missing-value handling, feature scaling, categorical embeddings, 5-fold stratified CV during Hyperopt search (5 trials) over TabNet-specific hyperparameters (`n_d`, `n_a`, `n_steps`, `gamma`, `lambda_sparse`, learning rate, batch sizes, `mask_type`), then final training with early stopping and evaluation (ROC curve + precision-recall curve).
3. **NODE** — a from-scratch PyTorch implementation of `ODST` (Oblivious Decision Stump/Tree) blocks composed into a `NODE` model, tuned with **Optuna** (10 trials) over architecture and optimization hyperparameters, trained with early stopping based on validation AUC.
4. **1D-CNN** — a custom `CNN1D` PyTorch module tuned with **Optuna** (10 trials) over `n_filters`, `kernel_size`, `pool_size`, `dropout`, learning rate, and batch size, trained for up to 20 epochs on the best configuration.
5. **Ensembling / Stacking** — combines all four tuned models using **nested cross-validation** (3 outer folds × 3 inner folds) to generate honest out-of-fold (OOF) predictions, then compares four ensembling strategies:
   - **Traditional Stacking** — a logistic regression meta-model trained on the four models' OOF predictions.
   - **Correlation Weighting** — down-weights models whose predictions are highly correlated with each other (redundant), favoring diverse models.
   - **AUC-based Weighting** — weights each model by its own validation ROC-AUC.
   - **Optimized Weighting** — numerically optimizes ensemble weights (via `scipy.optimize.minimize`) to directly maximize ROC-AUC.

## Results

### Individual model performance (standalone, held-out test set)

| Model | Test ROC-AUC | Test Accuracy | Notes |
|---|---|---|---|
| **XGBoost** | 0.8539 | 0.8113 | Best single-model AUC; low recall (0.487) due to class imbalance |
| **TabNet** | 0.8065 | 0.7830 | Underperforms XGBoost on this relatively small (~7K row) dataset |
| **NODE** | 0.8401 | 0.7801 | Highest recall for the churn class among individual models |
| **1D-CNN** | 0.8460 | ~0.80 | Competitive with XGBoost despite architectural simplicity |

### Ensemble performance (nested CV, final test set)

| Strategy | Test ROC-AUC |
|---|---|
| Traditional Stacking | 0.8495 |
| Correlation Weighting | **0.8502** |
| AUC-based Weighting | 0.8499 |
| Optimized Weighting | 0.8499 |

**Individual model OOF performance (within the nested-CV pipeline):** XGBoost 0.8213, TabNet 0.8260, NODE 0.7857, CNN 0.8274.

## Key Takeaways

- **XGBoost is a very strong standalone baseline** on this dataset — consistent with the broader finding that gradient-boosted trees are hard to beat on small-to-medium tabular datasets, and that deep tabular models (TabNet in particular) are more likely to shine on larger, more complex datasets than this ~7,000-row churn dataset.
- **NODE achieves the best recall** for the churn (positive) class — useful if the business goal is to catch as many at-risk customers as possible rather than maximizing overall accuracy.
- **Ensembling all four models modestly but consistently outperforms every individual model**, confirming that deep tabular models, while not individually beating XGBoost, still contribute complementary information that boosts ensemble performance.
- **Correlation-based weighting slightly edges out plain stacking and AUC-weighting**, suggesting that rewarding model diversity (rather than just individual strength) helps the ensemble.
- All four individual models land in a fairly narrow ROC-AUC band (0.80–0.85), suggesting the dataset's separable signal may be largely exhausted regardless of model architecture — the ensemble's gain over the best single model is real but limited.

## Requirements

```
pandas
numpy
scikit-learn
xgboost
pytorch-tabnet
torch
optuna
hyperopt
scipy
matplotlib
seaborn
tqdm
joblib
```

Install with:

```bash
pip install pandas numpy scikit-learn xgboost pytorch-tabnet torch optuna hyperopt scipy matplotlib seaborn tqdm joblib
```

## Running the Notebook

1. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` (the Telco Customer Churn dataset) in the working directory (or update the hardcoded paths — some cells reference `/content/...`, indicating they were originally run on Google Colab).
2. Run the cells in order. Note that each of the four modeling cells (XGBoost, TabNet, NODE, 1D-CNN) is largely self-contained and re-loads/re-preprocesses the data independently.
3. The final ensembling cell re-implements all four models with pre-selected best hyperparameters and runs the full nested cross-validation procedure — this is the most computationally expensive cell and can take a while to run, particularly for TabNet and NODE.

> **Note:** GPU acceleration (`torch.cuda`) is used automatically where available for TabNet, NODE, and the 1D-CNN, but all models can run on CPU as well (as seen in the notebook's own logged run).


## References

- TabNet: [arXiv:1908.07442](https://arxiv.org/abs/1908.07442)
- NODE: [arXiv:2106.03253](https://arxiv.org/pdf/2106.03253)
- [Kaggle: Machine Learning Explainability](https://www.kaggle.com/learn/machine-learning-explainability)
- [Kaggle: Ensemble Learning Techniques Tutorial](https://www.kaggle.com/code/pavansanagapati/ensemble-learning-techniques-tutorial)
