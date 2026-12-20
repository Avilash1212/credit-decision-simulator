"""Clean the Give Me Some Credit data and train logistic regression scorecards."""
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LATE = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfTimes90DaysLate"]
NAMES = {"RevolvingUtilizationOfUnsecuredLines": "Credit card usage", "age": "Age",
         "NumberOfTime30-59DaysPastDueNotWorse": "Payments 30-59 days late", "DebtRatio": "Debt ratio",
         "MonthlyIncome": "Monthly income", "NumberOfOpenCreditLinesAndLoans": "Open loans and cards",
         "NumberOfTimes90DaysLate": "Payments 90+ days late", "NumberRealEstateLoansOrLines": "Property loans",
         "NumberOfTime60-89DaysPastDueNotWorse": "Payments 60-89 days late", "NumberOfDependents": "Dependents",
         "income_missing": "Income not provided", "late_code_unknown": "Late-payment record unclear"}

def load_clean(path):
    df = pd.read_csv(path, index_col=0)
    df = df[df.age > 0]                                              # one impossible row
    y = df.pop("SeriousDlqin2yrs")
    X = df.copy()
    X["income_missing"] = X.MonthlyIncome.isna().astype(int)        # decision: median fill + flag
    X["late_code_unknown"] = X[LATE[0]].isin([96, 98]).astype(int)  # decision: 96/98 = unknown
    for c in LATE: X.loc[X[c].isin([96, 98]), c] = np.nan
    X["RevolvingUtilizationOfUnsecuredLines"] = X["RevolvingUtilizationOfUnsecuredLines"].clip(upper=2.5)
    return X, y

def split(X, y, seed=0):
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    cap = X_tr.DebtRatio.quantile(0.99)                              # cap learned on train only (no leakage)
    for d in (X_tr, X_va, X_te): d["DebtRatio"] = d.DebtRatio.clip(upper=cap)
    return X_tr, X_va, X_te, y_tr, y_va, y_te

def fit(X_tr, y_tr, cols):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    return m.fit(X_tr[cols], y_tr)

def reasons(model, row, cols, top=3):
    """Top factors pushing this applicant's risk UP, relative to an average applicant."""
    imp, sc, lr = model[0], model[1], model[2]
    x = sc.transform(imp.transform(row[cols].to_frame().T))[0]
    contrib = pd.Series(x * lr.coef_[0], index=cols)
    return [NAMES.get(c, c) for c in contrib[contrib > 0].sort_values(ascending=False).head(top).index]
