#Data Utils - loading, cleaning and column detection helpers
import pandas as pd
import numpy as np

# 🗃️Shared data store - the agent tools read the cleaned dataframe from here
store = {"raw": None, "df": None, "report": []}


# 📂Loading
def load_file(file, name: str) -> pd.DataFrame:
    if name.lower().endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)


# 🔍Column detection helpers
def find_date_col(df: pd.DataFrame):
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
    return None


def find_value_col(df: pd.DataFrame):
    nums = df.select_dtypes("number").columns.tolist()
    for key in ["revenue", "sales", "amount", "profit", "spend", "price", "total"]:
        for c in nums:
            if key in c.lower():
                return c
    return nums[0] if nums else None


def text_cols(df: pd.DataFrame):
    return df.select_dtypes(exclude=["number", "datetime", "bool"]).columns.tolist()


def find_group_cols(df: pd.DataFrame):
    return [c for c in text_cols(df) if 1 < df[c].nunique() <= 30]


def monthly_series(df: pd.DataFrame, value_col: str):
    date_col = find_date_col(df)
    if date_col is None or value_col not in df.columns:
        return None
    return df.set_index(date_col)[value_col].resample("MS").sum()


# 🧹Automatic cleaning - returns (clean_df, report)
def clean_data(df: pd.DataFrame):
    report = []
    df = df.copy()
    report.append(f"Original shape: {df.shape[0]} rows x {df.shape[1]} columns")

    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]

    # Duplicates
    dups = int(df.duplicated().sum())
    if dups:
        df = df.drop_duplicates()
        report.append(f"Removed {dups} duplicate rows")

    # Mostly empty columns
    empty_cols = [c for c in df.columns if df[c].isna().mean() > 0.6]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        report.append(f"Dropped mostly-empty columns: {empty_cols}")

    # Strip text, parse dates, convert numbers stored as text
    for c in text_cols(df):
        df[c] = df[c].astype(str).str.strip().where(df[c].notna())
        if any(k in c.lower() for k in ["date", "time", "month", "day"]):
            parsed = pd.to_datetime(df[c], errors="coerce")
            if parsed.notna().mean() > 0.8:
                df[c] = parsed
                report.append(f"Parsed '{c}' as a date column")

    for c in text_cols(df):
        cleaned = df[c].astype(str).str.replace(r"[,$₹%\s]", "", regex=True)
        as_num = pd.to_numeric(cleaned, errors="coerce")
        if df[c].notna().any() and as_num.notna().sum() >= 0.9 * df[c].notna().sum():
            df[c] = as_num
            report.append(f"Converted '{c}' to numeric")

    # Rows with no date cannot be used for trends
    date_col = find_date_col(df)
    if date_col is not None:
        bad = int(df[date_col].isna().sum())
        if bad:
            df = df.dropna(subset=[date_col])
            report.append(f"Dropped {bad} rows with an invalid '{date_col}'")

    # Missing values
    for c in df.columns:
        n = int(df[c].isna().sum())
        if n == 0 or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna(df[c].median())
            report.append(f"Filled {n} missing values in '{c}' with the median")
        else:
            df[c] = df[c].fillna("Unknown")
            report.append(f"Filled {n} missing values in '{c}' with 'Unknown'")

    df = df.reset_index(drop=True)
    report.append(f"Final shape: {df.shape[0]} rows x {df.shape[1]} columns")
    return df, report
