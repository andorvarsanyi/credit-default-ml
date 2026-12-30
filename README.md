# Does Machine Learning Beat a Well-Specified Scorecard?

**Predicting credit card default for 30,000 clients of a Taiwanese bank: logistic regression with ordinal and categorical repayment status vs. random forest vs. neural network**

Andor Varsanyi · MSc Banking and Finance · ZHAW School of Management and Law

🌐 [See all my projects on my portfolio website](https://andorvarsanyi.github.io)

Python · scikit-learn · TensorFlow/Keras · credit risk · model comparison · bootstrap inference · calibration · fairness checks · LaTeX research paper

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00) ![Reproducible](https://img.shields.io/badge/seeds-fixed-brightgreen) ![Paper](https://img.shields.io/badge/paper-PDF-red)

### Quick Access

* 📄 **Research paper:** [**Read the full PDF (`paper/paper.pdf`)**](paper/paper.pdf) *(46 pages, IMRAD structure, appendices with all tables and figures)* · [Markdown version](paper/paper.md) · [LaTeX sources](paper/latex/)
* 🐍 **Python Notebook:** [**Executed walk-through (`credit_default_ml.ipynb`)**](credit_default_ml.ipynb) *(every step from the raw Excel file to the last table, commented, with all outputs)*
* 📊 **Results:** [`results/`](results/) *(every table of the paper as CSV, plus the predictions of all four models)* · [`figures/`](figures/) *(25 charts)*
* 🗂 **Data:** [`data/`](data/) *(original UCI file, unchanged, and the cleaned CSV)* · [Data source](#data)
* 🔁 **Reproduce:** [How to run everything](#how-to-reproduce)

<table>
<tr>
<td align="center"><b>30,000</b><br>clients</td>
<td align="center"><b>4</b><br>models compared</td>
<td align="center"><b>0.777</b><br>best test AUC</td>
<td align="center"><b>10 + 5</b><br>extra splits and seeds</td>
<td align="center"><b>25</b><br>charts</td>
<td align="center"><b>46</b><br>page paper</td>
</tr>
</table>

---

### The 60-second version (for non-specialists)

A bank has to decide which credit card clients are likely to miss next month's payment. The standard tool is a simple, explainable statistical model (logistic regression). Many studies claim that machine learning does better, but they often give the simple model a handicap: they feed it the repayment history as a plain number, as if going from "1 month late" to "2 months late" meant the same as going from "7 to 8 months late".

I removed the handicap and measured what is left of the machine-learning advantage, with proper confidence intervals and ten repeated tests so that luck is not mistaken for skill.

**Result:** fixing the simple model closes about two-thirds of the gap. A random forest still wins, by a small but consistent margin. The much-hyped neural network does not reliably beat the fixed simple model. For a bank the practical message is that a well-specified, explainable model is a hard benchmark, and any fancier model has to prove itself against it.

### Why the question matters: the data are not linear

The default rate does not rise by a constant step with each month of delay. It is flat for clients who pay duly or use revolving credit, jumps to 34% after one month late and to 68% after two. A model that treats the status as a number cannot see this.

![Default rate by repayment status and credit limit](figures/fig_01_default_rates.png)

---

### The question

Banks usually score credit card clients with a logistic regression because its coefficients can be explained to customers and supervisors. **How much of the machine-learning advantage remains once the logistic regression is allowed to treat repayment status as categories?**

### The answer in five lines

1. **A better-specified logistic regression closes about two-thirds of the gap.** Treating repayment status as categories raises the test AUC from 0.743 to 0.765. The random forest reaches 0.777, so the gap between the ordinal logistic regression and the forest (0.034) shrinks to 0.012.
2. **The random forest still wins, by a small but reliable margin.** +0.012 AUC over the categorical logistic regression (95% bootstrap interval 0.007 to 0.018), and it stays ahead on all ten additional data splits (+0.002 to +0.013). Gradient boosting reaches the same 0.777.
3. **The neural network's edge is fragile.** +0.007 on the main split, but only +0.002 on average across ten further splits, and +0.003 (not significant) once the network gets the same categorical inputs.
4. **The scorecard is not obsolete.** The categorical logistic regression is calibrated about as well as the flexible models and stays fully interpretable.
5. **Gains are real but modest.** Among the 20% highest-risk clients the forest finds 33 more defaulters than the categorical logistic regression (1,019 vs. 986 of 1,991). Under an illustrative cost ratio of 2:1 for a missed default, the loss per 1,000 clients is 317 vs. 309.

![ROC curves on the test set](figures/fig_04_roc_curves.png)

---

## Key results

| Model | Test AUC [95% CI] | Average precision | Brier score | ECE | F1 (validation-tuned threshold) |
|---|---:|---:|---:|---:|---:|
| Constant-probability baseline | 0.500 | 0.221 | 0.172 | n/a | 0.000 |
| Logistic regression (ordinal status) | 0.743 [0.730, 0.755] | 0.494 | 0.146 | 0.033 | 0.518 |
| Logistic regression (categorical status) | 0.765 [0.753, 0.777] | 0.531 | 0.138 | 0.016 | 0.531 |
| **Random forest** | **0.777 [0.765, 0.789]** | **0.548** | **0.136** | 0.019 | **0.538** |
| Neural network | 0.771 [0.759, 0.783] | 0.536 | 0.137 | **0.013** | 0.533 |

<sub>Test set of 9,000 clients (stratified 50/20/30 split: 15,000 train, 6,000 validation, 9,000 test). Hyperparameters and decision thresholds are chosen on the validation set only. Intervals: 1,000-draw paired bootstrap over the test set. ECE: expected calibration error.</sub>

**What drives default.** The most recent repayment status (September) is the most important input in all four models. The odds of default are about 7.2 times higher for clients two months late than for clients paying on revolving credit (95% bootstrap interval 6.2 to 8.4) and about 3.95 times higher for three or more months (3.1 to 5.0). Permutation importance, partial dependence plots and odds ratios are in the notebook and in Appendix F of the paper.

## Findings in charts

### 1. Every model difference comes with an interval, and the ranking holds

The paired bootstrap shows that each AUC gap is positive in at least 99.3% of the 1,000 resamples. The ten extra random splits show the same ordering for the forest, while the neural network's lead over the categorical logistic regression shrinks to almost nothing.

<table>
<tr>
<td><img src="figures/fig_F10_bootstrap_auc_differences.png" alt="Bootstrap distribution of AUC differences"></td>
</tr>
<tr>
<td><img src="figures/fig_F18_repeated_splits.png" alt="Test AUC on ten further splits"></td>
</tr>
</table>

### 2. What the extra accuracy is worth for a bank

Ranking clients from riskiest to safest, the forest and the network catch slightly more defaulters in the top 20% than either logistic regression. The differences are small, which is exactly the point of the paper: the benefit is real but modest.

<table>
<tr>
<td width="50%"><img src="figures/fig_F11_cumulative_gains.png" alt="Cumulative gains"></td>
<td width="50%"><img src="figures/fig_05_precision_recall_curves.png" alt="Precision-recall curves"></td>
</tr>
</table>

### 3. What drives the predictions (and the explainable model agrees)

All four models rank the September repayment status first by a wide margin. The odds-ratio heatmap of the categorical logistic regression shows why: two months late multiplies the odds of default by 7.2, but three or more months by only 3.95. This is a conditional effect: nearly every client in the 3+ group was already two or more months late in August, so the August categories carry part of the risk. A numeric encoding cannot express a pattern like this.

<table>
<tr>
<td width="50%"><img src="figures/fig_07_permutation_importance.png" alt="Permutation importance"></td>
<td width="50%"><img src="figures/fig_F13_lr_odds_ratios.png" alt="Odds ratios of repayment status categories"></td>
</tr>
</table>

### 4. Can the probabilities be trusted? Calibration and partial dependence

A model used for pricing or provisioning needs probabilities, not only rankings. The ordinal logistic regression underestimates risk in the top deciles; the categorical version, the forest and the network are close to the diagonal.

<table>
<tr>
<td width="50%"><img src="figures/fig_06_calibration.png" alt="Calibration on the test set"></td>
<td width="50%"><img src="figures/fig_F14_partial_dependence.png" alt="Partial dependence plots"></td>
</tr>
</table>

### 5. From scores to decisions: thresholds and costs

Because only 22% of clients default, the usual 0.5 cut-off would miss most of them. Thresholds are chosen on the validation set (never on the test set), and the loss under different assumed cost ratios shows that the best model depends on how expensive a missed default is.

![Cost-minimizing thresholds and illustrative loss](figures/fig_F12_costs_and_thresholds.png)

---

## What this project demonstrates

| Skill | Where to see it |
|---|---|
| Leakage-free experimental design (split made before any exploratory analysis, thresholds and hyperparameters on validation only) | Notebook sections 4, 8 to 12; paper Section 2 |
| Feature engineering for credit data (renumbering, signed-log, pooling of rare categories, categorical encoding) | Notebook sections 3, 6; paper Sections 2.2, 2.3 |
| Model building: regularized logistic regression, random forest, neural network (Keras), gradient boosting | Notebook sections 8 to 10, 15 |
| Statistical inference: paired bootstrap, repeated splits, multiple seeds | Notebook section 12, 15; Figures F10, F18 |
| Probability quality: Brier score, calibration curves, expected calibration error | Figure 6, paper Section 3.2 |
| Interpretation: permutation importance, partial dependence, odds ratios with bootstrap intervals | Notebook section 13; Figures 7, F13, F14 |
| Business framing: capture rates, cost-based thresholds, illustrative loss | Notebook section 12; Appendix E.2, E.9, E.11 |
| Responsible modeling: error rates and calibration by gender, base-rate trade-off | Notebook section 14; paper Section 3.4 |
| Reproducible research: fixed seeds, pinned versions, every number written by code | `requirements.txt`, `results/` |

## Methodology

- **Data:** UCI *Default of Credit Card Clients* (Yeh, 2009): 30,000 clients, 23 features, April to September 2005, 22.1% defaults. The monthly columns are renumbered in calendar order (the original file counts backwards from September); the key is Table B1.
- **Design:** the split is made before any exploratory analysis, so no statistic involving the target uses validation or test data. Heavily skewed monetary variables get a signed-log transformation; features are standardized on the training set only.
- **Models:** L2-regularized logistic regression (ordinal and categorical repayment status, with rare delay categories pooled so that each has at least 100 training clients), random forest (300 trees), and a feed-forward neural network (25-32-16-1, ReLU, dropout 0.3, early stopping on validation loss). Hyperparameters are tuned on the validation set.
- **Evaluation:** AUC, average precision, Brier score, accuracy, precision, recall, F1, calibration curves and expected calibration error; thresholds chosen on validation, never on test; paired bootstrap confidence intervals for every model difference.
- **Robustness:** five random seeds, ten additional stratified splits, removal of duplicate feature rows, additional finance ratios (utilization, payment ratios), a gradient-boosting benchmark, identical categorical inputs for all models, bootstrap intervals for the odds ratios.
- **Fairness check:** results with and without gender as an input, error rates and calibration by gender, with the base-rate trade-off discussed in the paper.

## Limitations

- One bank, one country and six months of history (2005); no macroeconomic variation.
- Single stratified split for the main comparison; the ten further splits are descriptive and overlap.
- The neural network is small and tuned on a limited grid; a larger tuning budget could change its ranking.
- No weight-of-evidence scorecard with grouped continuous variables; the benchmark is a categorical-status logistic regression, not a full industry scorecard.
- Cost figures are illustrative, not estimates of real portfolio economics.

## Repository structure

```
credit-default-ml/
├── credit_default_ml.ipynb   # the whole project: raw file to final table, commented, executed
├── data/
│   ├── default of credit card clients.xls   # original UCI file, unchanged
│   └── credit_card_clients_cleaned.csv      # renamed columns, written by the notebook
├── results/    # every paper table as CSV, predictions of all models, key_numbers.json
├── figures/    # 25 PNG figures (300 dpi)
├── paper/      # paper.pdf, paper.md and the LaTeX sources
├── requirements.txt
└── LICENSE
```

## How to reproduce

```bash
git clone https://github.com/andorvarsanyi/credit-default-ml.git
cd credit-default-ml
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook credit_default_ml.ipynb               # Kernel > Restart & Run All
```

A full run takes about 18 minutes on a two-core CPU (the network is trained 25 times across the checks) and rewrites `figures/`, `results/` and the cleaned CSV. All seeds are 42 and TensorFlow runs with deterministic operations, so the numbers match the paper with the pinned package versions. The notebook reads the data by a relative path, so start Jupyter from the repository root.

## Data

Yeh, I.-C. (2009). *Default of credit card clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. License: CC BY 4.0. The file is included unchanged.

## Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `TensorFlow / Keras` · `matplotlib` · `Jupyter` · `LaTeX`

## References

- Butaru, F., Chen, Q., Clark, B., Das, S., Lo, A. W., & Siddique, A. (2016). Risk and risk management in the credit card industry. *Journal of Banking & Finance*, 72, 218–239.
- Khandani, A. E., Kim, A. J., & Lo, A. W. (2010). Consumer credit-risk models via machine-learning algorithms. *Journal of Banking & Finance*, 34(11), 2767–2787.
- Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring. *European Journal of Operational Research*, 247(1), 124–136.
- Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.

The full reference list is in the [paper](paper/paper.pdf).

## Author

**Andor Varsanyi**, MSc Banking and Finance, ZHAW School of Management and Law

## License

Code: MIT (see `LICENSE`). The paper layout uses the [ZHAW thesis template](https://github.com/matteodelucchi/ZHAW_thesis-template) by Matteo Delucchi and others (CC BY-NC-SA 3.0). The data belong to their original authors (see [Data](#data)).
