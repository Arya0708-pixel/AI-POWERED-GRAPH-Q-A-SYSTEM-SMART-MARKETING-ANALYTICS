import os
import pandas as pd
import matplotlib.pyplot as plt
from neo4j import GraphDatabase
import gradio as gr
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from langchain_core.output_parsers import StrOutputParser
import matplotlib
matplotlib.use("Agg")

# Load env / setup clients
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
llm = ChatOpenAI(api_key=OPENAI_API_KEY, model=MODEL_NAME, temperature=0)

# Prompts & Chains
cypher_prompt = ChatPromptTemplate.from_template("""
You are a Cypher expert. Use ONLY the schema below to write valid Cypher queries. Output ONLY the Cypher query in triple backticks. Answer based on comparison.

{schema}

User question: {question}
""")

explanation_prompt = ChatPromptTemplate.from_template("""
You are a business analyst.
Given the user question and the Neo4j query result, produce a clean, structured answer in **Markdown**.
Do NOT include the Cypher query or DB syntax.
Give a short descriptive chart title if a chart is relevant.

Your answer must have two parts:

1. Summary – bullet points
2. Table – a Markdown table with the returned rows

Question: {question}
Neo4j Result: {cypher_result}

Output format:
Summary:
- Point 1
- Point 2

Table:
| Column1 | Column2 |
|---------|---------|
| ...     | ...     |
""")

generate_cypher_chain = LLMChain(llm=llm, prompt=cypher_prompt, output_parser=StrOutputParser())
explanation_chain = LLMChain(llm=llm, prompt=explanation_prompt, output_parser=StrOutputParser())

# Helper: schema extraction
def get_dynamic_graph_schema():
    with driver.session() as session:
        node_results = session.run(
            "CALL db.schema.nodeTypeProperties() YIELD nodeType, propertyName RETURN nodeType, collect(propertyName) AS properties"
        ).data()
        rel_results = session.run(
            "MATCH (a)-[r]->(b) RETURN DISTINCT type(r) AS relType, labels(a)[0] AS sourceNodeType, labels(b)[0] AS targetNodeType"
        ).data()
    node_schema = {node["nodeType"]: node["properties"] for node in node_results}
    relationship_schema = [
        {"relType": rel["relType"], "sourceNodeType": rel["sourceNodeType"], "targetNodeType": rel["targetNodeType"]}
        for rel in rel_results
    ]
    return {"nodes": node_schema, "relationships": relationship_schema}

def format_graph_schema(graph_json):
    lines = ["Graph Schema:", "Node Labels and Their Properties:"]
    for label, props in graph_json["nodes"].items():
        lines.append(f"- {label} ({', '.join(props)})")
    lines.append("\nValid Relationships:")
    for rel in graph_json["relationships"]:
        lines.append(f"- ({rel['sourceNodeType']})-[:{rel['relType']}]->({rel['targetNodeType']})")
    lines.append("Only use these relationships and properties. Do NOT make up new ones.")
    return "\n".join(lines)

# Run Cypher + convert types
def run_cypher(query):
    with driver.session() as session:
        result = session.run(query)
        rows = []
        from datetime import date
        for record in result:
            row = record.data()
            # convert Neo4j Date/Duration objects to python-friendly types
            for k, v in list(row.items()):
                try:
                    if hasattr(v, "year") and hasattr(v, "month") and hasattr(v, "day"):
                        row[k] = date(v.year, v.month, v.day)
                    elif hasattr(v, "days") or hasattr(v, "months") or hasattr(v, "seconds"):
                        total_days = getattr(v, "days", 0) + getattr(v, "months", 0) * 30 + getattr(v, "seconds", 0) / 86400
                        row[k] = round(total_days, 2)
                    else:
                        row[k] = v
                except Exception:
                    row[k] = v
            rows.append(row)
        return rows

# Plotting logic
def plot_data_as_chart(data, chart_choice="auto"):
    """
    chart_choice: 'auto', 'bar', 'line', 'pie'
    Auto rule:
      - If x looks datetime OR x numeric with ordering => line
      - If comparing categories vs numeric => bar
      - Else => pie
    Fallbacks:
      - If numeric y not available, do frequency counts and plot bar/pie
    Returns: matplotlib.Figure or None
    """
    if not data:
        return None
    df = pd.DataFrame(data)
    if df.empty:
        return None

    # Normalize column names (remove dotted prefixes)
    df.columns = [str(col).split('.')[-1] for col in df.columns]

    # Convert columns to numeric when possible (but keep non-numeric)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="ignore")

    # If single-row wide result, transpose it for plotting
    if df.shape[0] == 1 and df.shape[1] > 1:
        row = df.iloc[0]
        df = pd.DataFrame({"Category": row.index.astype(str), "Value": row.values})

    # Need at least one x and one y candidate
    if df.shape[1] >= 2:
        x_col = df.columns[0]
        y_col = df.columns[1]
    else:
        # nothing meaningful to plot
        return None

    # Try to coerce y -> numeric to see if numeric data exists
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")

    # If selected forced chart:
    forced = chart_choice.lower() if chart_choice else "auto"

    # Fallback to counts if y has no numeric entries
    if df[y_col].notna().sum() == 0:
        # use frequency counts on x_col
        counts = df[x_col].astype(str).value_counts().reset_index()
        counts.columns = [x_col, "Count"]
        df = counts
        y_col = "Count"

    # If after fallback there's no data to plot, bail
    df = df.dropna(subset=[y_col])
    if df.empty:
        return None

    # Decide chart_type
    chart_type = "bar"
    if forced in ("bar", "line", "pie"):
        chart_type = forced
        # if forced type is incompatible, we'll attempt sensible fallback below
    else:
        # Auto heuristic:
        # If x is datetime-like -> line
        if pd.api.types.is_datetime64_any_dtype(df[x_col]) or pd.api.types.is_datetime64_any_dtype(pd.to_datetime(df[x_col], errors="coerce")):
            chart_type = "line"
        # If y is numeric and x is categorical -> bar (comparison)
        elif pd.api.types.is_numeric_dtype(df[y_col]) and (pd.api.types.is_object_dtype(df[x_col]) or df[x_col].nunique() < 20):
            chart_type = "bar"
        else:
            # If small number of categories -> pie otherwise bar
            if df[x_col].nunique() <= 6:
                chart_type = "pie"
            else:
                chart_type = "bar"

    # Attempt to produce the requested chart; if it fails, try fallbacks
    fig = None
    def try_bar(dfx, xc, yc):
        figb, axb = plt.subplots(figsize=(8, 5))
        dfx.plot(kind="bar", x=xc, y=yc, ax=axb, legend=False)
        axb.set_xlabel(xc)
        axb.set_ylabel(yc)
        axb.set_title(f"{yc} by {xc}")
        axb.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        return figb

    def try_line(dfx, xc, yc):
        figl, axl = plt.subplots(figsize=(8, 5))
        # If x is convertible to datetime, sort by datetime
        try:
            maybe_dt = pd.to_datetime(dfx[xc], errors="coerce")
            if maybe_dt.notna().sum() > 0:
                dfx = dfx.copy()
                dfx[xc] = maybe_dt
                dfx = dfx.sort_values(xc)
        except Exception:
            pass
        dfx.plot(kind="line", x=xc, y=yc, ax=axl, marker="o", legend=False)
        axl.set_xlabel(xc)
        axl.set_ylabel(yc)
        axl.set_title(f"{yc} over {xc}")
        plt.tight_layout()
        return figl

    def try_pie(dfx, xc, yc):
        figp, axp = plt.subplots(figsize=(6, 6))
        series = dfx.set_index(xc)[yc]
        series.plot(kind="pie", autopct="%1.1f%%", ax=axp)
        axp.set_ylabel("")
        axp.set_title(f"{yc} distribution")
        plt.tight_layout()
        return figp

    # Attempt primary choice
    try:
        if chart_type == "bar":
            fig = try_bar(df, x_col, y_col)
        elif chart_type == "line":
            # require numeric y
            if not pd.api.types.is_numeric_dtype(df[y_col]):
                # fallback: count-based line won't make sense -> convert to counts
                counts = df[x_col].astype(str).value_counts().reset_index()
                counts.columns = [x_col, "Count"]
                fig = try_line(counts, x_col, "Count")
            else:
                fig = try_line(df, x_col, y_col)
        elif chart_type == "pie":
            # pie only if reasonably small number of categories
            if df[x_col].nunique() > 40:
                # too many categories — fall back to bar of top 10
                topn = df.set_index(x_col)[y_col].nlargest(10).reset_index()
                fig = try_bar(topn, x_col, y_col)
            else:
                fig = try_pie(df, x_col, y_col)
    except Exception as e:
        print("Primary chart error:", e)
        fig = None

    # If primary failed, try fallback order: bar -> line -> pie
    if fig is None:
        for fallback in ("bar", "line", "pie"):
            if fallback == chart_type:
                continue
            try:
                if fallback == "bar":
                    fig = try_bar(df, x_col, y_col)
                elif fallback == "line":
                    if pd.api.types.is_numeric_dtype(df[y_col]):
                        fig = try_line(df, x_col, y_col)
                elif fallback == "pie":
                    if df[x_col].nunique() <= 100:
                        fig = try_pie(df, x_col, y_col)
            except Exception as e:
                print(f"Fallback {fallback} failed:", e)
            if fig is not None:
                break

    # Final guard
    if fig is None:
        print("⚠️ Could not create any chart for this dataset.")
    return fig

# Pipeline
def langchain_pipeline(user_question, chart_choice):
    # 1. schema
    GRAPH_SCHEMA = get_dynamic_graph_schema()
    schema_text = format_graph_schema(GRAPH_SCHEMA)

    # 2. generate cypher
    raw_query = generate_cypher_chain.run(schema=schema_text, question=user_question).strip()
    # Strip backticks / code fences safely
    if raw_query.startswith("```"):
        lines = [l for l in raw_query.splitlines() if not l.strip().startswith("```")]
        cypher_query = "\n".join(lines).strip()
    else:
        cypher_query = raw_query

    # 3. run cypher
    result = run_cypher(cypher_query)

    # 4. explanation (LLM -> Markdown)
    answer = explanation_chain.run(question=user_question, cypher_result=result)
    if not isinstance(answer, str):
        answer = str(answer)

    # 5. plotting (only if asked)
    fig = None
    if chart_choice and chart_choice.lower() != "none":
        fig = plot_data_as_chart(result, chart_choice=chart_choice.lower())

    return answer, fig

# Gradio wiring
def handle_submit(question, chart_pref):
    answer, fig = langchain_pipeline(question, chart_pref)

    # Ensure types are safe for Gradio
    answer = str(answer)
    if fig is not None and not hasattr(fig, "savefig"):
        fig = None

    return answer, fig

with gr.Blocks() as demo:
    gr.Markdown("#Markk")
    question = gr.Textbox(label="Ask a question about the graph", lines=2)
    chart_pref = gr.Radio(["Auto", "Bar", "Line", "Pie", "None"], label="Chart preference", value="Auto")
    submit = gr.Button("Submit")
    output_text = gr.Markdown(label="Answer")        # Markdown so table renders
    output_plot = gr.Plot(label="Chart", visible=True)
    submit.click(fn=handle_submit, inputs=[question, chart_pref], outputs=[output_text, output_plot])

if __name__ == "__main__":
    demo.launch()
