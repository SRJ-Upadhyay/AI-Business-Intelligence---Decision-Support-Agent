#Tools - analysis tools used by the specialized agents
import warnings
warnings.filterwarnings("ignore")

# Importing Libraries
import numpy as np
import pandas as pd
from langchain.tools import tool
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from data_utils import store, find_date_col, find_value_col, monthly_series, text_cols

NO_DATA = "Error: No dataset loaded. Ask the user to upload a CSV or Excel file."


def pick_col(df, value_col: str):
    col = value_col or find_value_col(df)
    if col is None or col not in df.columns:
        return None
    return col


# ---------- 📊 EDA tools ----------
@tool
def dataset_overview() -> str:
    """Return the shape, columns, data types, cleaning report and summary statistics of the dataset."""
    df = store["df"]
    if df is None:
        return NO_DATA
    text = f"Rows: {len(df)}, Columns: {len(df.columns)}\n"
    text += "Columns: " + ", ".join(f"{c} ({t})" for c, t in df.dtypes.astype(str).items()) + "\n"
    text += "Cleaning steps: " + " | ".join(store["report"]) + "\n"
    nums = df.select_dtypes("number")
    if nums.shape[1]:
        text += nums.describe().round(2).to_string()
    return text


@tool
def correlation_tool() -> str:
    """Find the strongest correlations between numeric columns."""
    df = store["df"]
    if df is None:
        return NO_DATA
    corr = df.select_dtypes("number").corr()
    if corr.shape[0] < 2:
        return "Error: need at least two numeric columns."
    pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    pairs = pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(5)
    return "Strongest correlations:\n" + "\n".join(f"{a} vs {b}: {v:.2f}" for (a, b), v in pairs.items())


@tool
def trend_tool(value_col: str = "") -> str:
    """Show the monthly trend, last month change, best and worst month of a numeric column (auto-detected if blank)."""
    df = store["df"]
    if df is None:
        return NO_DATA
    col = pick_col(df, value_col)
    if col is None:
        return f"Error: column '{value_col}' not found. Available columns: {list(df.columns)}"
    s = monthly_series(df, col)
    if s is None or len(s) < 2:
        return "Error: need a date column covering at least 2 months."
    change = s.pct_change().iloc[-1] * 100
    text = f"Monthly {col} (last 6 months):\n"
    text += "\n".join(f"{d:%b %Y}: {v:,.0f}" for d, v in s.tail(6).items())
    text += f"\nLast month change vs previous month: {change:+.1f}%"
    text += f"\nBest month: {s.idxmax():%b %Y} ({s.max():,.0f}), worst month: {s.idxmin():%b %Y} ({s.min():,.0f})"
    return text


@tool
def group_performance(group_col: str, value_col: str = "") -> str:
    """Rank groups (e.g. Region or Product) by total value and by recent growth (last 3 months vs previous 3 months)."""
    df = store["df"]
    if df is None:
        return NO_DATA
    col = pick_col(df, value_col)
    if col is None or group_col not in df.columns:
        return f"Error: check column names. Available columns: {list(df.columns)}"
    totals = df.groupby(group_col)[col].sum().sort_values(ascending=False)
    text = f"Top {group_col} by total {col}:\n" + totals.head(5).round(0).to_string()
    text += f"\nLowest {group_col} by total {col}:\n" + totals.tail(3).round(0).to_string()
    date_col = find_date_col(df)
    if date_col is not None:
        end = df[date_col].max()
        recent = df[df[date_col] > end - pd.DateOffset(months=3)]
        prev = df[(df[date_col] <= end - pd.DateOffset(months=3)) & (df[date_col] > end - pd.DateOffset(months=6))]
        growth = (recent.groupby(group_col)[col].sum() / prev.groupby(group_col)[col].sum() - 1) * 100
        growth = growth.replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
        shown = growth if len(growth) <= 6 else pd.concat([growth.head(3), growth.tail(3)])
        if len(shown):
            text += "\nGrowth % (last 3 months vs previous 3 months):\n" + shown.round(1).to_string()
    return text


@tool
def why_change_tool(group_col: str, value_col: str = "") -> str:
    """Explain why the last month changed versus the previous month by showing which groups (e.g. Region, Product) drove the rise or fall."""
    df = store["df"]
    if df is None:
        return NO_DATA
    col = pick_col(df, value_col)
    if col is None or group_col not in df.columns:
        return f"Error: check column names. Available columns: {list(df.columns)}"
    date_col = find_date_col(df)
    if date_col is None:
        return "Error: no date column found."
    m = df[date_col].dt.to_period("M")
    months = sorted(m.unique())
    if len(months) < 2:
        return "Error: need at least 2 months of data."
    last, prev = months[-1], months[-2]
    a = df[m == last].groupby(group_col)[col].sum()
    b = df[m == prev].groupby(group_col)[col].sum()
    diff = a.sub(b, fill_value=0).sort_values()
    text = f"{col} changed {a.sum() - b.sum():+,.0f} from {prev} to {last}.\n"
    drops, gains = diff[diff < 0].head(3), diff[diff > 0].tail(3)
    text += f"Biggest declines by {group_col}:\n" + (drops.round(0).to_string() if len(drops) else "none")
    text += f"\nBiggest gains by {group_col}:\n" + (gains.round(0).to_string() if len(gains) else "none")
    return text


# ---------- 🔮 Forecasting ----------
def make_forecast(df, col: str, periods: int = 3):
    s = monthly_series(df, col)
    if s is None or len(s) < 6:
        return None
    try:
        seasonal = "add" if len(s) >= 24 else None
        model = ExponentialSmoothing(s, trend="add", damped_trend=True, seasonal=seasonal,
                                     seasonal_periods=12 if seasonal else None).fit()
        fc = model.forecast(periods)
        err = float(np.std(model.resid))
        return s, fc, fc - 1.96 * err, fc + 1.96 * err
    except Exception:
        return None


@tool
def forecast_tool(periods: int = 3, value_col: str = "") -> str:
    """Forecast the next N months of a numeric column such as revenue, sales or quantity (demand). Column is auto-detected if blank."""
    df = store["df"]
    if df is None:
        return NO_DATA
    col = pick_col(df, value_col)
    if col is None:
        return f"Error: column '{value_col}' not found. Available columns: {list(df.columns)}"
    res = make_forecast(df, col, periods)
    if res is None:
        return "Error: forecasting needs a date column with at least 6 months of data."
    s, fc, low, high = res
    text = f"Forecast of monthly {col} (last actual month: {s.iloc[-1]:,.0f}):\n"
    text += "\n".join(f"{d:%b %Y}: {v:,.0f} (range {l:,.0f} to {h:,.0f})" for d, v, l, h in zip(fc.index, fc, low, high))
    text += f"\nNext month vs last actual month: {(fc.iloc[0] / s.iloc[-1] - 1) * 100:+.1f}%"
    return text


# ---------- 🚨 Anomaly detection ----------
def find_anomalies(df, top: int = 10):
    nums = df.select_dtypes("number").dropna()
    if nums.shape[0] < 20 or nums.shape[1] == 0:
        return None
    iso = IsolationForest(contamination=0.02, random_state=42)
    flags = iso.fit_predict(nums)
    scores = iso.score_samples(nums)
    bad = df.loc[nums.index[flags == -1]].copy()
    bad["anomaly_score"] = scores[flags == -1]
    return bad.sort_values("anomaly_score").head(top), int((flags == -1).sum())


@tool
def anomaly_tool() -> str:
    """Detect unusual rows (anomalies) in the numeric data using Isolation Forest."""
    df = store["df"]
    if df is None:
        return NO_DATA
    res = find_anomalies(df)
    if res is None:
        return "Error: need at least 20 rows and one numeric column."
    bad, n = res
    return f"{n} anomalies found out of {len(df)} rows ({n / len(df) * 100:.1f}%). Most unusual rows:\n" + bad.head(5).round(2).to_string()


# ---------- 👥 Churn prediction ----------
def churn_column(df):
    if df is None:
        return None
    return next((c for c in df.columns if "churn" in c.lower()), None)


@tool
def churn_tool() -> str:
    """Train a churn model and return the churn rate, model AUC and top drivers of churn (needs a column with 'churn' in its name)."""
    df = store["df"]
    if df is None:
        return NO_DATA
    col = churn_column(df)
    if col is None:
        return "Error: no churn column found in this dataset."
    try:
        y = df[col]
        if pd.api.types.is_numeric_dtype(y):
            y = (y > 0).astype(int)
        else:
            y = y.astype(str).str.lower().isin(["yes", "y", "1", "true", "churned"]).astype(int)
        if y.nunique() < 2:
            return "Error: the churn column has only one class."
        X = df.drop(columns=[col]).select_dtypes(exclude=["datetime"])
        X = X.drop(columns=[c for c in X.columns if "id" in c.lower().split("_")])
        X = X.drop(columns=[c for c in text_cols(X) if X[c].nunique() > 30])
        X = pd.get_dummies(X, drop_first=True)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        model.fit(X_train, y_train)
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        top = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(5)
        text = f"Churn rate: {y.mean() * 100:.1f}%\nModel ROC-AUC on test data: {auc:.2f}\nTop churn drivers:\n"
        return text + "\n".join(f"{k}: {v:.3f}" for k, v in top.items())
    except Exception as e:
        return f"Error: could not train churn model ({e})"
