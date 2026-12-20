#AI Business Intelligence & Decision Support Agent - LangGraph workflow
import os
import warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv
load_dotenv()

# Importing Libraries
from typing import TypedDict, Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from bi_tools import (dataset_overview, correlation_tool, trend_tool, group_performance,
                      why_change_tool, forecast_tool, anomaly_tool, churn_tool, churn_column)
from data_utils import store

# 🧠LLM Setup
llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
                             temperature=0.1, google_api_key=os.getenv("GOOGLE_API_KEY"))


# ---------- Step 1: Specialized agents ----------
eda_agent = create_agent(
    llm,
    tools=[dataset_overview, correlation_tool, trend_tool, group_performance, why_change_tool],
    system_prompt=("You are a Data Analyst agent. Use your tools to explore the dataset, find trends, "
                   "correlations, top and bottom performers, and explain WHY a metric changed. "
                   "Base every answer on tool outputs only.")
)

forecast_agent = create_agent(
    llm,
    tools=[forecast_tool, trend_tool, group_performance],
    system_prompt=("You are a Forecasting agent. Use your tools to predict future revenue, sales or demand "
                   "and to find which groups have the highest growth potential. "
                   "Mention the forecast range and be honest about uncertainty.")
)

risk_agent = create_agent(
    llm,
    tools=[anomaly_tool, why_change_tool, trend_tool],
    system_prompt=("You are a Business Risk agent. Use your tools to find anomalies, declining areas "
                   "and potential business risks. Explain why each one matters.")
)

churn_agent = create_agent(
    llm,
    tools=[churn_tool],
    system_prompt=("You are a Customer Churn agent. Use your tool to estimate churn, "
                   "name the main churn drivers and suggest how to retain customers.")
)


# ---------- Step 2: Helpers ----------
def get_text(msg) -> str:
    return str(msg.text)


def run_agent(agent, task: str) -> str:
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": task}]})
        return get_text(result["messages"][-1])
    except Exception as e:
        return f"Error: {e}"


def make_task(state, focus: str) -> str:
    cols = ", ".join(store["df"].columns) if store["df"] is not None else "no dataset loaded"
    return (f"Business question: {state['question']}\n"
            f"Your focus: {focus}\n"
            f"Dataset columns: {cols}\n"
            "Use your tools to get real numbers from the dataset, then answer in 5 short bullet points. "
            "Never invent numbers.")


def merge_dicts(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


def parse_label(text: str) -> str:
    text = text.strip().lower()
    for label in ["forecast", "risk", "churn", "full", "eda"]:
        if label in text:
            return label
    return "eda"


# ---------- Step 3: State ----------
class BIState(TypedDict):
    question : str
    query_type : str
    results : Annotated[dict, merge_dicts]
    final_answer : str


# ---------- Step 4: Nodes ----------
def eda_node(state: BIState):
    print("[Branch 1] EDA agent running...")
    task = make_task(state, "descriptive analysis, trends, top/bottom performers and reasons for changes")
    return {"results": {"eda": run_agent(eda_agent, task)}}


def forecast_node(state: BIState):
    print("[Branch 2] Forecast agent running...")
    task = make_task(state, "forecast of revenue/sales/demand and growth potential")
    return {"results": {"forecast": run_agent(forecast_agent, task)}}


def risk_node(state: BIState):
    print("[Branch 3] Risk agent running...")
    task = make_task(state, "anomalies, declining areas and business risks")
    return {"results": {"risk": run_agent(risk_agent, task)}}


def churn_node(state: BIState):
    print("[Branch 4] Churn agent running...")
    if churn_column(store["df"]) is None:
        return {"results": {"churn": "Not available - the dataset has no churn column."}}
    task = make_task(state, "customer churn and retention")
    return {"results": {"churn": run_agent(churn_agent, task)}}


def classifier_node(state: BIState):
    prompt = ("Classify this business question into ONE label:\n"
              "eda - descriptive or 'why' questions about sales, products, regions, trends\n"
              "forecast - future predictions, revenue or demand forecasting, growth potential\n"
              "risk - anomalies, unusual values, business risks, problems\n"
              "churn - customer churn or retention\n"
              "full - asks for recommendations, actions or an overall review\n"
              f"Question: {state['question']}\n"
              "Answer with the label only.")
    return {"query_type": parse_label(get_text(llm.invoke(prompt)))}


def route_query(state: BIState):
    if state["query_type"] == "full":
        nodes = ["eda", "forecast", "risk"]
        if churn_column(store["df"]) is not None:
            nodes.append("churn")
        return nodes
    return [state["query_type"]]


def findings_text(state: BIState) -> str:
    return "\n\n".join(f"### {k.upper()} AGENT\n{v}" for k, v in state["results"].items())


def answer_node(state: BIState):
    prompt = ("You are a senior business analyst. Answer the question using ONLY the findings below.\n"
              f"Question: {state['question']}\n\n"
              f"Findings:\n{findings_text(state)}\n\n"
              "Give a clear, friendly, and precise answer: the reason (why), the numbers that prove it, "
              "and 2-3 recommended actions.")
    return {"final_answer": get_text(llm.invoke(prompt))}


def report_node(state: BIState):
    prompt = ("You are a senior business analyst writing a business performance report in Markdown.\n"
              f"Use ONLY the findings below.\n\nFindings:\n{findings_text(state)}\n\n"
              "Sections: Executive Summary, Key Metrics and Trends, Forecast, Risks and Anomalies, "
              "Customer Churn (skip if not available), Recommended Actions (prioritised). "
              "Give a clear, friendly, and precise report.")
    return {"final_answer": get_text(llm.invoke(prompt))}


# ---------- Step 5: Graph 1 - Q&A (classifier -> route -> agents -> answer) ----------
chat_graph = StateGraph(BIState)
chat_graph.add_node("classifier", classifier_node)
chat_graph.add_node("eda", eda_node)
chat_graph.add_node("forecast", forecast_node)
chat_graph.add_node("risk", risk_node)
chat_graph.add_node("churn", churn_node)
chat_graph.add_node("answer", answer_node)

chat_graph.add_edge(START, "classifier")
chat_graph.add_conditional_edges("classifier", route_query, ["eda", "forecast", "risk", "churn"])
chat_graph.add_edge("eda", "answer")
chat_graph.add_edge("forecast", "answer")
chat_graph.add_edge("risk", "answer")
chat_graph.add_edge("churn", "answer")
chat_graph.add_edge("answer", END)
chat_app = chat_graph.compile()


# ---------- Step 6: Graph 2 - Report (all agents in parallel -> report) ----------
report_graph = StateGraph(BIState)
report_graph.add_node("eda", eda_node)
report_graph.add_node("forecast", forecast_node)
report_graph.add_node("risk", risk_node)
report_graph.add_node("churn", churn_node)
report_graph.add_node("report", report_node)

report_graph.add_edge(START, "eda")
report_graph.add_edge(START, "forecast")
report_graph.add_edge(START, "risk")
report_graph.add_edge(START, "churn")
report_graph.add_edge("eda", "report")
report_graph.add_edge("forecast", "report")
report_graph.add_edge("risk", "report")
report_graph.add_edge("churn", "report")
report_graph.add_edge("report", END)
report_app = report_graph.compile()
