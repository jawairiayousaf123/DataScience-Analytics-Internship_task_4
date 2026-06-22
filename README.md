# Medical Cost Prediction using Linear Regression

## 🎯 Task Objective
Medical insurance pricing requires data-driven frameworks to accurately project healthcare risks and expenses. The primary objective of this project is to build an explanatory predictive regression model to estimate individual medical insurance charges. By utilizing demographic and health metrics from the Medical Cost Personal Dataset, this project uncovers the precise drivers behind insurance billing, allowing companies to optimize premium strategies and future claim processing.

---

## 🛠️ Approach & Methodology

The project follows a rigorous end-to-end machine learning pipeline tailored for continuous regression tasks:

1. **Dataset Overview & Auditing:**
   * Parsed the source dataset containing 1,338 individual records across 7 demographic and health features.
   * Conducted structural validation (`df.info()`) and missing-value audits (`df.isnull().sum()`), confirming a complete data matrix with zero missing values.

2. **Exploratory Data Analysis (EDA):**
   * Engineered univariate distributions (`sns.histplot`) to analyze structural tail skews in the target variable (`charges`).
   * Plotted bivariate regression lines (`sns.regplot`) to map interactions across continuous features like `age` and `bmi` against billed insurance costs.
   * Constructed box plots to visually isolate the direct impact of categorical habits (`smoker`) on overall charge dispersion.
   * Evaluated multicollinearity and feature cross-correlations by transforming properties into temporary dummies and plotting a `coolwarm` heatmap.

3. **Data Preprocessing & Encoding:**
   * Applied one-hot encoding using `pd.get_dummies(drop_first=True)` to map nominal text attributes (`sex`, `smoker`, `region`) into model-ready binary vectors without triggering multicollinearity (the dummy variable trap).
   * Isolated input variables ($X$) from the continuous target variable ($y$, `charges`).
   * Executed a structured **80/20 train-test split** using a defined random seed to guarantee reproducible model validation metrics.

4. **Model Architecture & Validation:**
   * Deployed a **Linear Regression** model to calculate an optimal hyper-plane across the processed input spaces.
   * Formulated performance diagnostics utilizing three key regression metrics: Mean Absolute Error (**MAE**), Root Mean Squared Error (**RMSE**), and the Coefficient of Determination (**R² Score**).
   * Conducted residual analysis by plotting prediction errors against expected values to verify model assumptions.

---

## 📊 Results and Insights

### 1. Model Performance Summary
The Linear Regression model effectively captures variance thresholds in personal healthcare spending:
* **R² Score:** Measures the proportion of variance successfully explained by the feature relationships.
* **MAE & RMSE Metrics:** Track average dollar deviation and penalize extreme prediction discrepancies, highlighting exactly how closely predictions align with actual company bills.
* **Residual Analysis:** The residual plots show clustered variance distributions, suggesting that while the linear model captures the baseline trends perfectly, secondary feature relationships can be mined further.

### 2. Feature Importance & Coefficients Analysis
Evaluating the internal coefficients (`model.coef_`) sorted by predictive impact revealed the following real-world insights:

* **The Smoking Penalty:** **Smoking status is unequivocally the most dominant driver** of high medical bills. Smokers face massive financial premiums due to the elevated long-term health risks associated with tobacco use.
* **Physical & Biological Degradation Metrics:** Both `bmi` and `age` share reliable positive slopes. As individuals age or report higher body fat scales, overall base charges trend upward predictably due to standard compounding health vulnerabilities.
* **Minor Factors:** Variables such as geographic region or specific gender identities yielded small regression coefficients, proving they add very little predictive weight during the automated risk assessment process.

---

## 📁 Repository File Structure
* `insurance.csv` - Raw structured text data containing medical billing profiles.
* `Medical_Cost_Regression.ipynb` - Commented Jupyter Notebook detailing the code execution, regression equations, and Seaborn charts.
* `README.md` - Executive project brief summary.
