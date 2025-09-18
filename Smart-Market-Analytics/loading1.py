import os
import pandas as pd
from dotenv import load_dotenv, find_dotenv
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

# Load .env
load_dotenv(find_dotenv())

# Neo4j connection
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

# Load CSVs
base_path = "/Users/sanjanrao/Downloads/curr pro/SourceData"
program_df = pd.read_csv(f"{base_path}/Program.csv")
channel_df = pd.read_csv(f"{base_path}/Channel.csv")
campaign_df = pd.read_csv(f"{base_path}/Campaign.csv")
engagement_df = pd.read_csv(f"{base_path}/Engagement.csv")
leads_df = pd.read_csv(f"{base_path}/Leads.csv")
contacts_df = pd.read_csv(f"{base_path}/Contacts.csv")
accounts_df = pd.read_csv(f"{base_path}/Account.csv")


program_df['Start_Date'] = pd.to_datetime(program_df['Start_Date'], errors='coerce').dt.date
program_df['End_Date'] = pd.to_datetime(program_df['End_Date'], errors='coerce').dt.date

campaign_df['Start_Date'] = pd.to_datetime(campaign_df['Start_Date'], errors='coerce').dt.date
campaign_df['End_Date'] = pd.to_datetime(campaign_df['End_Date'], errors='coerce').dt.date

# Example: if the date columns are "ProgramDate" in Program
engagement_df['Engagement_Date'] = pd.to_datetime(engagement_df['Engagement_Date'], errors='coerce').dt.date


# Normalize columns
dfs = [program_df, channel_df, campaign_df, engagement_df, leads_df, contacts_df, accounts_df]
for df in dfs:
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Create nodes
def create_node(tx, label, id_key, row):
    tx.run(f"MERGE (n:{label} {{{id_key}: $id}}) SET n += $props", id=row[id_key], props=dict(row))

# Create relationships
def create_relationship(tx, query, params):
    tx.run(query, **params)

# Step 1: Create nodes and relationships
with driver.session() as session:
    for _, row in program_df.iterrows():
        session.execute_write(create_node, "Program", "program_id", row)

    for _, row in channel_df.iterrows():
        session.execute_write(create_node, "Channel", "channel_id", row)

    for _, row in campaign_df.iterrows():
        session.execute_write(create_node, "Campaign", "campaign_id", row)
        session.execute_write(create_relationship, """
            MATCH (c:Campaign {campaign_id: $campaign_id})
            MATCH (p:Program {program_id: $program_id})
            MERGE (p)<-[:PART_OF_PROGRAM]-(c)
        """, {"campaign_id": row["campaign_id"], "program_id": row["program_id"]})
        session.execute_write(create_relationship, """
            MATCH (c:Campaign {campaign_id: $campaign_id})
            MATCH (ch:Channel {channel_id: $channel_id})
            MERGE (c)-[:USES_CHANNEL]->(ch)
        """, {"campaign_id": row["campaign_id"], "channel_id": row["channel_id"]})

    for _, row in leads_df.iterrows():
        session.execute_write(create_node, "Lead", "lead_id", row)
        session.execute_write(create_relationship, """
            MATCH (l:Lead {lead_id: $lead_id})
            MERGE (a:Account {account_id: $account_id})
            SET a.account_id = $account_id
            MERGE (l)-[:BELONG_TO_ACCOUNT]->(a)
        """, {"lead_id": row["lead_id"], "account_id": row["account_id"]})

    for _, row in engagement_df.iterrows():
        session.execute_write(create_node, "Engagement", "engagement_id", row)
        session.execute_write(create_relationship, """
            MATCH (e:Engagement {engagement_id: $engagement_id})
            MATCH (c:Campaign {campaign_id: $campaign_id})
            MERGE (c)<-[:ENAGAGEMENT_IN_CAMPIGN]-(e)
        """, {"engagement_id": row["engagement_id"], "campaign_id": row["campaign_id"]})
        session.execute_write(create_relationship, """
            MATCH (e:Engagement {engagement_id: $engagement_id})
            MATCH (l:Lead {lead_id: $lead_id})
            MERGE (e)-[:ENGAGED_LEAD]->(l)
        """, {"engagement_id": row["engagement_id"], "lead_id": row["lead_id"]})

    for _, row in contacts_df.iterrows():
        session.execute_write(create_node, "Contact", "contact_id", row)
        session.execute_write(create_relationship, """
            MATCH (c:Contact {contact_id: $contact_id})
            MATCH (l:Lead {lead_id: $lead_id})
            MERGE (l)<-[:ASSOCIATED_CONTACT]-(c)
        """, {"contact_id": row["contact_id"], "lead_id": row["lead_id"]})
        session.execute_write(create_relationship, """
            MATCH (c:Contact {contact_id: $contact_id})
            MATCH (a:Account {account_id: $account_id})
            MERGE (c)-[:WORKS_AT]->(a)
        """, {"contact_id": row["contact_id"], "account_id": row["account_id"]})

    for _, row in accounts_df.iterrows():
        session.execute_write(create_node, "Account", "account_id", row)

print("✅ All nodes and relationships created successfully.")

# Step 2: Embedding
model = SentenceTransformer("all-MiniLM-L6-v2")

embedding_targets = {
    "Program": (program_df, "program_name"),
    "Channel": (channel_df, "channel_name"),
    "Campaign": (campaign_df, "campaign_name"),
    "Engagement": (engagement_df, "engagement_id"),
    "Lead": (leads_df, "lead_id"),
    "Contact": (contacts_df, "contact_id"),
    "Account": (accounts_df, "account_name"),
}

def set_embedding(tx, label, id_field, node_id, embedding):
    tx.run(f"""
        MATCH (n:{label} {{{id_field}: $node_id}})
        SET n.embedding = $embedding
    """, node_id=node_id, embedding=[float(x) for x in embedding])

# Step 3: Clean and Upload Embeddings
with driver.session() as session:
    for label, (df, text_col) in embedding_targets.items():
        if text_col not in df.columns:
            print(f"Skipping {label}: column '{text_col}' not found.")
            continue

        # Clean text
        df = df[df[text_col].notnull()]
        df = df[df[text_col].astype(str).str.strip() != ""]
        if df.empty:
            print(f"Skipping {label}: no valid '{text_col}' entries.")
            continue

        id_field = f"{label.lower()}_id"
        texts = df[text_col].astype(str).tolist()
        embeddings = model.encode(texts)

        for i, row in df.iterrows():
            node_id = row[id_field]
            session.execute_write(set_embedding, label, id_field, node_id, embeddings[i])
        print(f"Uploaded embeddings for {label}")

driver.close()
print("✅ All embeddings uploaded to Neo4j.")