# 📈 AI Business Intelligence & Decision Support Agent

An AI-powered business intelligence platform that analyses company data, finds business problems, predicts future trends and recommends actions. Upload a sales or customer dataset and ask questions in plain English. Specialized **LangGraph** agents powered by **Gemini** answer with real numbers from your data.

Instead of just showing charts, it answers questions like:

- Why did sales decrease last month?
- Which products are underperforming?
- What will next month's revenue look like?
- Which regions have the highest growth potential?
- What actions should the business take to improve revenue?

---

## 🎯 Result

The agent answers a business question using real numbers computed from the uploaded dataset, then explains the reasons and recommends actions.

**Query:** *"Which products are underperforming?"*

![Agent answering a business query](assets/result_underperforming_products.png)

The analyst identified the underperforming products, backed each one with figures from the data (3-month growth, December 2025 revenue drop), and ended with recommended actions. Every answer also has an expandable **Agent findings** panel showing which agent handled the question and the raw findings behind the answer.

---

## ✨ Features

| Area | What it does |
|---|---|
| **Automated Data Analysis** | CSV/Excel upload, automatic cleaning, EDA, interactive Plotly charts, correlations and trends |
| **Predictive Analytics** | Sales/revenue and demand forecasting (Holt-Winters), churn prediction (Random Forest), anomaly detection (Isolation Forest) |
| **AI Business Analyst** | Natural-language questions, explanations from analytical results, risk identification, downloadable performance reports |
| **Agentic Workflow** | Four specialized LangGraph agents: EDA, Forecast, Risk and Churn |

---

## 🧠 How it works

```mermaid
flowchart LR
    Q[Business question] --> C[Classifier]
    C -->|eda| E[EDA agent]
    C -->|forecast| F[Forecast agent]
    C -->|risk| R[Risk agent]
    C -->|churn| H[Churn agent]
    C -->|full| E & F & R
    E --> A[Answer node]
    F --> A
    R --> A
    H --> A
    A --> O[Answer with numbers, reasons and actions]
```

- **Ask the Analyst:** the classifier routes the question to the right agent(s). Broad questions such as "what actions should we take?" fan out to several agents in parallel.
- **Business Report:** all agents run in parallel, then a report node writes a Markdown report you can download.
- Each agent calls analysis tools on the cleaned dataframe, so the numbers come from the data and not from the LLM's guesses.

| Agent | Job |
|---|---|
| EDA agent | Trends, correlations, top/bottom performers, "why did it change?" |
| Forecast agent | Revenue/demand forecast, growth potential |
| Risk agent | Anomalies, declining areas, business risks |
| Churn agent | Churn rate and churn drivers (needs a `churn` column) |

---

## 🛠️ Tech stack

Python, LangGraph, LangChain, Google Gemini, Streamlit, Plotly, pandas, scikit-learn, statsmodels

---

## 📁 Project structure

```
app.py               Streamlit UI (EDA, forecast, anomalies, chat, report)
bi_agents.py         LangGraph workflow (4 specialized agents + 2 graphs)
bi_tools.py          Analysis tools (EDA, trend, forecast, anomaly, churn)
data_utils.py        Loading, auto-cleaning, column detection
make_sample_data.py  Creates data/sample_sales.csv and data/sample_customers.csv
data/                Sample datasets
assets/              README screenshots
requirements.txt     Dependencies
.env.example         Copy to .env and add your Gemini key
```

---

## 🤖 Choosing models

Each task can use a different model, from any provider LangChain supports (Google Gemini, OpenAI, Anthropic, Groq, Ollama, and others). Set them in `.env`:

```
# Default model (classifier and specialized agents)
LLM_PROVIDER=google_genai
LLM_MODEL=gemini-3.5-flash

# Optional: heavier model for Ask the Analyst answers
ANALYST_PROVIDER=
ANALYST_MODEL=

# Optional: heavier model for the Business Report
REPORT_PROVIDER=
REPORT_MODEL=
```

Leave the `ANALYST_*` and `REPORT_*` values blank to use the default model for everything. Example for OpenAI on the analyst and report tasks:

```
LLM_PROVIDER=google_genai
LLM_MODEL=gemini-3.5-flash
ANALYST_PROVIDER=openai
ANALYST_MODEL=gpt-4o
REPORT_PROVIDER=openai
REPORT_MODEL=gpt-4o
```

Then install the provider package (for example `uv pip install langchain-openai`), uncomment it in `requirements.txt`, and add its API key to `.env`.

**Tips**
- **Analyst and Report tasks** make one model call each in lite mode, so a heavier model costs little quota and gives the best writing.
- **Other tasks** are fine on the default model.
- **Free-tier limits** are set per model and per provider, and they change. Check your provider's current limits before picking a model.
- **Lite mode** works with any chat model. **Full mode** (`AGENT_MODE=full`) needs a model that supports tool calling.

## 🚀 Setup (Windows + uv)

```
uv venv
.venv\Scripts\activate
uv pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

Add your `GOOGLE_API_KEY` to `.env` before running. The EDA, forecast and anomaly tabs work without a key. The chat and report tabs need it.

If your key does not support the default model, change `GEMINI_MODEL` in `.env`.

**Free-tier quota:** lite mode (the default) makes about one model call per question or report. See *Choosing models* below.

To regenerate the sample data: `python make_sample_data.py`

---

## 💡 Usage

1. Pick **Sample sales data** in the sidebar, or upload your own CSV/Excel file.
2. Explore the **Overview & EDA**, **Forecast** and **Anomalies & Churn** tabs.
3. Open **Ask the Analyst** and type a business question.
4. Open **Business Report** to generate and download a full performance report.

---

## ☁️ Deployment (Render)

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Environment variable: `GOOGLE_API_KEY`

---
