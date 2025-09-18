import os
import re
import json
import warnings
from io import BytesIO
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
from neo4j import GraphDatabase
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr

# === Suppress Warnings ===
warnings.filterwarnings("ignore")

# === Load environment variables ===
load_dotenv()

# === Configuration ===
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-4o"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "marketing2")

# === Setup OpenAI client ===
client = OpenAI(api_key=OPENAI_API_KEY)

# === Neo4j Driver ===
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# === Step 1: Extract graph schema ===
def generate_graph_schema_json():
    with driver.session() as session:
        node_props_result = session.run("CALL db.schema.nodeTypeProperties()")
        node_schema = {}
        for record in node_props_result:
            labels = record.get("nodeLabels", [])
            prop = record.get("propertyName", "")
            for label in labels:
                node_schema.setdefault(label, []).append(prop)

        rel_props_result = session.run("CALL db.schema.relTypeProperties()")
        relationships = set()
        for record in rel_props_result:
            rel_type = record.get("relType", "")
            source_labels = record.get("sourceNodeLabels", [])
            target_labels = record.get("targetNodeLabels", [])
            for src in source_labels:
                for tgt in target_labels:
                    relationships.add(f"{src}-[:{rel_type}]->{tgt}")

        return {
            "nodes": {label: sorted(set(props)) for label, props in node_schema.items()},
            "relationships": sorted(relationships)
        }

# === Step 2: Ask OpenAI LLM ===
def ask_openai(messages):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0
    )
    return response.choices[0].message.content

# === Step 3: Extract Cypher query ===
def extract_cypher(text):
    code_blocks = re.findall(r"cypher(.*?)", text, re.DOTALL)
    if not code_blocks:
        code_blocks = re.findall(r"(.*?)", text, re.DOTALL)
    return code_blocks[0].strip() if code_blocks else ""

# === Step 4: Run Cypher query ===
def run_cypher(query):
    with driver.session() as session:
        result = session.run(query)
        return [record.data() for record in result]

# === Step 5: Auto chart generation ===
def generate_chart_auto(data, chart_type="Auto"):
    if not data:
        return None
    df = pd.DataFrame(data)
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(include='object').columns.tolist()

    if len(numeric_cols) >= 1 and len(categorical_cols) >= 1:
        x = categorical_cols[0]
        y = numeric_cols[0]
        fig, ax = plt.subplots()

        if chart_type.lower() == "pie":
            df.groupby(x)[y].sum().plot(kind='pie', ax=ax, autopct='%1.1f%%', ylabel="")
        elif chart_type.lower() == "bar":
            df.groupby(x)[y].sum().plot(kind='bar', ax=ax)
        elif chart_type.lower() == "line":
            df.groupby(x)[y].sum().plot(kind='line', ax=ax)
        elif chart_type.lower() == "scatter":
            ax.scatter(df[x], df[y])
        else:
            # Auto mode (old logic)
            unique_vals = df[x].nunique()
            if unique_vals <= 5:
                df.groupby(x)[y].sum().plot(kind='pie', ax=ax, autopct='%1.1f%%', ylabel="")
            elif unique_vals < 10:
                df.groupby(x)[y].sum().plot(kind='bar', ax=ax)
            elif unique_vals >= 10 and len(df) < 20:
                df.groupby(x)[y].sum().plot(kind='line', ax=ax)
            else:
                ax.scatter(df[x], df[y])

        ax.set_title(f"{y} by {x}")
        plt.xticks(rotation=45)
        plt.tight_layout()

        buf = BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        plt.close(fig)
        return Image.open(buf)
    return None


# === Step 6: Full QA Agent pipeline ===
def query_agent(user_question, chart_type="None"):
    try:
        schema_json = json.dumps(generate_graph_schema_json(), indent=2)
        cypher_prompt = [
            {
                "role": "system",
                "content": (
                    "You are a Cypher expert. Use ONLY the following schema (in JSON) "
                    "to generate valid Cypher queries. Return ONLY the Cypher query in a code block.\n"
                    f"Schema:\n{schema_json}"
                )
            },
            {"role": "user", "content": user_question}
        ]
        cypher_response = ask_openai(cypher_prompt)
        cypher_query = extract_cypher(cypher_response)

        if not cypher_query.strip().lower().startswith(("match", "with", "call")):
            return f"❌ Invalid Cypher query generated:\n{cypher_query}", None

        data = run_cypher(cypher_query)

        answer_prompt = [
           {
                "role": "system",
                "content": (
                    "You are a senior data analyst. Your task is to give the clearest, most accurate answer "
                    "to the user's business question using ONLY the provided Neo4j query result data. "
                    "Rules:\n"
                    "- Begin with 'Answer:'\n"
                    "- Be factual and precise — avoid speculation.\n"
                    "- Include key figures, comparisons, and trends when possible.\n"
                    "- Present numbers with proper formatting and units if available.\n"
                    "- If the result is empty, explicitly say 'No matching data found.'\n"
                    "- Write in short, direct sentences so that the answer is easy to read."
                    "- Always provide the data in a clean, well-formatted markdown table with proper column alignment.\n"
                    "- Ensure the table has clear headers, and all numeric values are right-aligned."
                    "- Always present the query result in a *markdown table* with proper borders. Example:\n"
                    """You are a business analyst.
                    Given the user question and the Neo4j query result, produce a clean, structured answer in *Markdown*.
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
                    """
                )
            },
            {
                "role": "user",
                "content": f"My question: {user_question}\nResult: {data}"
            }
        ]
        answer = ask_openai(answer_prompt)

        chart = None
        if chart_type.lower() != "none":
            chart = generate_chart_auto(data, chart_type)

        return f"🟩 {answer}", chart

    except Exception as e:
        return f"❌ Error: {str(e)}", None


# === Step 7: Gradio UI ===
def gradio_interface(user_input, chart_type):
    return query_agent(user_input, chart_type)

gr.Interface(
    fn=gradio_interface,
    inputs=[
        gr.Textbox(label="Ask your graph question"),
        gr.Radio(
            ["None", "Auto", "Pie", "Bar", "Line", "Scatter"],
            label="Select chart type",
            value="None"
        )
    ],
    outputs=[
        gr.Textbox(label="LLM Answer"),
        gr.Image(type="pil", label="Graph Visualization")
    ],
    title="📊 Neo4j + OpenAI Cypher QA Agent with Custom Chart",
    description="Ask a question about your Neo4j graph. Select the chart type to visualize the result."
).launch()
