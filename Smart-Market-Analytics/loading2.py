import os
import json
import warnings
from dotenv import load_dotenv
from unstructured.partition.pdf import partition_pdf
from openai import OpenAI
from neo4j import GraphDatabase

# === Suppress Warnings ===
warnings.filterwarnings("ignore")

# === Load environment variables ===
load_dotenv()

# === Set OpenAI API Key ===
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file.")
client = OpenAI(api_key=api_key)

# === Neo4j Connection Class ===
class Neo4jConnection:
    def __init__(self, uri, user, password):
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password))
        except Exception as e:
            print(f"❌ Failed to connect to Neo4j: {e}")
            raise

    def close(self):
        if self.driver:
            self.driver.close()

    def execute_query(self, query, parameters=None, database="neo4j2"):
        try:
            with self.driver.session(database=database) as session:
                session.run(query, parameters or {})
        except Exception as e:
            print(f"❌ Failed to execute query:\n{query}\nError: {e}")

# === Utility Functions ===
def clean_entity(name):
    if not name:
        return ""
    return name.strip().replace('"', '').replace("'", "")

def chunk_text(text, chunk_size=2000):
    for i in range(0, len(text), chunk_size):
        yield text[i:i + chunk_size]

def get_embedding(text):
    try:
        response = client.embeddings.create(
            input=[text],
            model="text-embedding-3-small"
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"❌ Embedding error for '{text}': {e}")
        return None

# === OpenAI Extraction ===
def extract_entities_and_relationships_with_openai(text_chunk):
    prompt = f"""
From the text below, extract entities (like people, companies, job titles) and their relationships.
Format the output as a JSON object with two keys: "entities" and "relationships".
- "entities" should be a list of objects, each with "name" and "label" (e.g., PERSON, ORGANIZATION, JOB_TITLE).
- "relationships" should be a list of objects, each with "source", "target", and "type" (e.g., WORKS_AT, REPORTS_TO).

Text: "{text_chunk}"
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        content = response.choices[0].message.content.strip()

        if content.startswith("```json"):
            content = content[7:-3].strip()

        result = json.loads(content)
        return result.get("entities", []), result.get("relationships", [])
    except json.JSONDecodeError as e:
        print(f"❌ JSON decode error: {e}")
        print(f"Received content:\n{content}")
        return [], []
    except Exception as e:
        print(f"❌ OpenAI API error: {e}")
        return [], []

# === Graph Creation Logic ===
def create_pdf_graph(conn, file_path, database_name="neo4j2"):
    try:
        print(f"📄 Processing file: {file_path}")
        elements = partition_pdf(filename=file_path)
        full_text = "\n".join([str(el) for el in elements])
        text_chunks = chunk_text(full_text)

        total_entities = 0
        total_relationships = 0

        for chunk in text_chunks:
            entities, relationships = extract_entities_and_relationships_with_openai(chunk)

            # Create nodes with embeddings
            for entity in entities:
                name = clean_entity(entity.get("name"))
                label = clean_entity(entity.get("label", "Entity"))
                if name:
                    embedding = get_embedding(name)
                    if embedding:
                        query = f"""
                        MERGE (e:{label} {{name: $name}})
                        SET e.embedding = $embedding
                        """
                        conn.execute_query(query, {"name": name, "embedding": embedding}, database=database_name)
                    else:
                        query = f"MERGE (e:{label} {{name: $name}})"
                        conn.execute_query(query, {"name": name}, database=database_name)
            total_entities += len(entities)

            # Create relationships
            for rel in relationships:
                source = clean_entity(rel.get("source"))
                target = clean_entity(rel.get("target"))
                rel_type = clean_entity(rel.get("type", "RELATED_TO")).upper().replace(" ", "_")

                if source and target and rel_type:
                    query = f"""
                    MATCH (a {{name: $source}})
                    MATCH (b {{name: $target}})
                    MERGE (a)-[r:{rel_type}]->(b)
                    """
                    conn.execute_query(query, {"source": source, "target": target}, database=database_name)
            total_relationships += len(relationships)

        print(f"✅ Created {total_entities} entity nodes.")
        print(f"✅ Created {total_relationships} relationships.")

    except FileNotFoundError:
        print(f"❌ File not found: {file_path}")
    except Exception as e:
        print(f"❌ Error processing file: {e}")

# === Entry Point ===
def main():
    # List of PDF files and their target Neo4j databases
    files_to_process = [
        {
            "path": "/Users/sanjanrao/Downloads/Market/SourceData/Unstructured/Accounts_descriptions.pdf",
            "database": "neo4j2"
        },
        {
            "path": "/Users/sanjanrao/Downloads/Market/SourceData/Unstructured/Contacts_Description.pdf",
            "database": "neo4j2"
        },
        {
            "path": "/Users/sanjanrao/Downloads/Market/SourceData/Unstructured/Leads_Description.pdf",
            "database": "neo4j2"
        }
    ]

    conn = None
    try:
        conn = Neo4jConnection("neo4j://127.0.0.1:7687", "neo4j", "marketing2")
        for item in files_to_process:
            create_pdf_graph(conn, item["path"], item["database"])
    finally:
        if conn:
            conn.close()
            print("🔒 Neo4j connection closed.")

# === Run ===
if __name__ == "__main__":
    main()
