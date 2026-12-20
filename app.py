#Streamlit UI - AI Business Intelligence & Decision Support Agent
import os
import io
import warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv
load_dotenv()

# Importing Libraries
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from data_utils import store, load_file, clean_data, find_date_col, find_value_col, find_group_cols, monthly_series
from bi_tools import make_forecast, find_anomalies, churn_tool, churn_column

# 🔑The AI agents need the Gemini key - the data tabs still work without it
HAS_KEY = bool(os.getenv("GOOGLE_API_KEY"))
if HAS_KEY:
    from bi_agents import chat_app, report_app

st.set_page_config(page_title="AI Business Intelligence Agent", page_icon="📈", layout="wide")
st.title("📈 AI Business Intelligence & Decision Support Agent")


# ---------- Step 1: Data source ----------
@st.cache_data(show_spinner=False)
def prepare(content: bytes, name: str):
    raw = load_file(io.BytesIO(content), name)
    df, report = clean_data(raw)
    return raw, df, report


st.sidebar.header("📂 Data Source")
source = st.sidebar.radio("Choose data", ["Upload my file", "Sample sales data", "Sample customer churn data"])

if source == "Upload my file":
    uploaded = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    if uploaded is None:
        st.info("👈 Upload a CSV/Excel file or pick a sample dataset to begin.")
        st.stop()
    raw, df, report = prepare(uploaded.getvalue(), uploaded.name)
else:
    path = "data/sample_sales.csv" if source == "Sample sales data" else "data/sample_customers.csv"
    if not os.path.exists(path):
        st.error("Sample data not found - run: python make_sample_data.py")
        st.stop()
    with open(path, "rb") as f:
        raw, df, report = prepare(f.read(), path)

# The agent tools read the dataframe from this shared store
store["raw"] = raw
store["df"] = df
store["report"] = report

date_col = find_date_col(df)
num_cols = df.select_dtypes("number").columns.tolist()
group_cols = find_group_cols(df)
default_val = find_value_col(df)

if not num_cols:
    st.error("This dataset has no numeric columns to analyse.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview & EDA", "🔮 Forecast", "🚨 Anomalies & Churn",
                                        "💬 Ask the Analyst", "📄 Business Report"])


# ---------- Step 2: Overview & EDA ----------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing values (raw data)", int(raw.isna().sum().sum()))

    with st.expander("🧹 Automatic cleaning report"):
        for line in report:
            st.write("•", line)

    st.dataframe(df.head(20))

    val = st.selectbox("Metric", num_cols, index=num_cols.index(default_val), key="eda_val")
    monthly = monthly_series(df, val)
    if monthly is not None:
        st.plotly_chart(px.line(monthly.reset_index(), x=date_col, y=val, markers=True, title=f"Monthly {val}"))

    if group_cols:
        grp = st.selectbox("Break down by", group_cols)
        agg = df.groupby(grp)[val].sum().sort_values(ascending=False).reset_index()
        st.plotly_chart(px.bar(agg, x=grp, y=val, title=f"{val} by {grp}"))

    if len(num_cols) > 1:
        corr = df[num_cols].corr().round(2)
        st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Correlation heatmap"))


# ---------- Step 3: Forecast ----------
with tab2:
    if date_col is None:
        st.warning("No date column found - forecasting needs a date column.")
    else:
        fc_val = st.selectbox("Column to forecast (pick a quantity column for demand forecasting)",
                              num_cols, index=num_cols.index(default_val), key="fc_val")
        periods = st.slider("Months to forecast", 1, 12, 3)
        res = make_forecast(df, fc_val, periods)
        if res is None:
            st.warning("Forecasting needs at least 6 months of data.")
        else:
            history, fc, low, high = res
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=history.index, y=history.values, name="Actual"))
            fig.add_trace(go.Scatter(x=fc.index, y=fc.values, name="Forecast", line=dict(dash="dash")))
            fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]),
                                     y=list(high.values) + list(low.values[::-1]),
                                     fill="toself", fillcolor="rgba(0,100,200,0.15)",
                                     line=dict(color="rgba(0,0,0,0)"), name="95% range"))
            fig.update_layout(title=f"Monthly {fc_val} - actual vs forecast")
            st.plotly_chart(fig)
            st.dataframe(pd.DataFrame({"Forecast": fc.round(0), "Low": low.round(0), "High": high.round(0)}))


# ---------- Step 4: Anomalies & Churn ----------
with tab3:
    st.subheader("🚨 Anomaly detection")
    res = find_anomalies(df)
    if res is None:
        st.warning("Need at least 20 rows and one numeric column.")
    else:
        bad, n = res
        st.write(f"Found **{n}** unusual rows ({n / len(df) * 100:.1f}% of the data). Most unusual:")
        st.dataframe(bad)

    st.subheader("👥 Customer churn prediction")
    if churn_column(df) is None:
        st.info("No churn column found. Try the 'Sample customer churn data' option.")
    elif st.button("Train churn model"):
        st.text(churn_tool.invoke({}))


# ---------- Step 5: Ask the Analyst ----------
with tab4:
    if not HAS_KEY:
        st.warning("Add GOOGLE_API_KEY to your .env file to use the AI analyst.")
    else:
        st.caption("Try: Why did sales decrease last month? | Which products are underperforming? | "
                   "What will next month's revenue look like? | What actions should we take?")
        if "messages" not in st.session_state:
            st.session_state.messages = []
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

        question = st.chat_input("Ask a business question about your data")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("🤖 Agents are analysing your data..."):
                    out = chat_app.invoke({"question": question, "query_type": "", "results": {}, "final_answer": ""})
                st.markdown(out["final_answer"])
                with st.expander(f"🔎 Agent findings (route: {out['query_type']})"):
                    for k, v in out["results"].items():
                        st.markdown(f"**{k.upper()} agent**\n\n{v}")
            st.session_state.messages.append({"role": "assistant", "content": out["final_answer"]})


# ---------- Step 6: Business Report ----------
with tab5:
    if not HAS_KEY:
        st.warning("Add GOOGLE_API_KEY to your .env file to generate reports.")
    else:
        if st.button("📄 Generate business performance report"):
            with st.spinner("🤖 All agents are working in parallel..."):
                out = report_app.invoke({"question": "Create a full business performance report with trends, "
                                                     "forecast, risks and recommended actions",
                                         "query_type": "", "results": {}, "final_answer": ""})
            st.session_state.report = out["final_answer"]
        if st.session_state.get("report"):
            st.markdown(st.session_state.report)
            st.download_button("⬇️ Download report (.md)", st.session_state.report, file_name="business_report.md")
