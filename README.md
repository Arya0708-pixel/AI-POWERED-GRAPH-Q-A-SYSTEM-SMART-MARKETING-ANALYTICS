Smart Market Analytics
This project is a Neo4j-powered Marketing Knowledge Graph integrating structured and unstructured marketing data into one unified system.It features two specialized AI agents.

Files & Roles
1)loading1.py
Loads structured marketing data from multiple CSVs into Neo4j as nodes and relationships, then generates embeddings for selected properties.

#Key steps:

-Load config & connect to Neo4j using credentials from .env.

-Read CSV files for different entities, clean and normalize column names.

-Create nodes for each CSV row using MERGE.

-Create relationships (e.g., Campaign → Program, Lead → Account).

-Generate embeddings with SentenceTransformer(all-MiniLM-L6-v2) for key text fields.

-Upload embeddings to Neo4j as a property embedding for each node.

2)loading2.py
Extracts unstructured data from PDFs, uses OpenAI to identify entities/relationships, stores them in Neo4j, and adds embeddings.

#Key steps:

-Read PDFs using unstructured.partition.pdf.

-Chunk text into 2000-character segments.

-Send each chunk to GPT-4o with a prompt to extract:

-Entities: {name, label} (e.g., PERSON, ORGANIZATION).

-Relationships: {source, target, type}.

-Store entities as nodes (with label) in Neo4j, adding embedding from OpenAI’s text-embedding-3-small.

-Store relationships between entities with MERGE.

3)agent1.py
Handles structured marketing data that was loaded into Neo4j from CSVs (loading1.py).

#How it works:

-Reads Neo4j schema (nodes, properties, relationships).

-Uses two-agent pipeline to(Cypher+Visualization):

-Convert a user’s natural language question into a Cypher query.

-Run the query on Neo4j structured data.

-Format the result into a clear Markdown answer (summary + table).

-Generates visualizations (bar, line, pie, or auto) using matplotlib.

-Gradio UI allows the user to enter a question and choose chart type.

-Data Source: Structured CSVs imported by loading1.py (Program, Channel, Campaign, Engagement, Lead, Contact, Account) with pre-computed embeddings for semantic search.

4)agent2.py
Handles unstructured entity–relationship data extracted from PDFs (loading2.py).

#How it works:

-Reads Neo4j schema for the unstructured graph data.

-Uses direct OpenAI API calls to:

-Turn the user’s natural language question into a Cypher query.

-Execute the query in Neo4j.

-Generate a business-friendly answer with summary + table.

-Automatically chooses a suitable chart type (pie, bar, line, scatter, or auto) and plots it with matplotlib.

-Gradio UI for question input and chart selection.

Data Source: Unstructured entity–relationship graph created by loading2.py.

Full Pipeline
loading1.py → Load structured CSV data into Neo4j (structured graph).

loading2.py → Extract entities/relationships from PDFs into Neo4j (unstructured graph).

agent1.py → Query structured graph.

agent2.py → Query unstructured graph.
