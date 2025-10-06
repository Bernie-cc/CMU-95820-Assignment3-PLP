import os
import sys
import shutil

# Add src directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from buildIndex import DataIndexer
from RAG import NaiveRAG
from chromadb import PersistentClient
from chromadb.config import Settings
from langchain_huggingface import HuggingFaceEmbeddings

# Configuration
REBUILD_DB = True  # Set to True if you want to rebuild the database

# Step 1: Build vector index
if REBUILD_DB and os.path.exists("./chroma_db"):
    print("Rebuilding database...")
    shutil.rmtree("./chroma_db")
    print("Old database removed")

if not os.path.exists("./chroma_db"):
    print("Building new database...")
    indexer = DataIndexer(source_dir="./data")
    indexer.build_index()
    print("Database built successfully")
else:
    print("ChromaDB already exists")
    # check how many documents are in chroma_db
    try:
        chroma_db = PersistentClient(
            path="./chroma_db",
            settings=Settings(anonymized_telemetry=False)
        )
        collection = chroma_db.get_collection("rag_documents")
        print(f"ChromaDB contains {collection.count()} documents")
    except Exception as e:
        print(f"Error reading existing database: {e}")
        print("Rebuilding database...")
        shutil.rmtree("./chroma_db")
        indexer = DataIndexer(source_dir="./data")
        indexer.build_index()
        print("Database rebuilt successfully")

# Step 2: Load RAG system for querying
rag = NaiveRAG(config_path="config.json")
rag.load_embedding_model()
rag.load_llm_model()
rag.load_index("./chroma_db")

# Step 3: Query
question = "What are the factors and how do they work?"
result = rag.query(question)

# print the result
print("-"*100)
print(f"Question: {question}")
print("-"*100)
print("Answer: ", result["answer"])
print("-"*100)
print("Retrieved Documents:")
for i, doc in enumerate(result["retrieved_documents"]):
    print(f"Document {i+1}:")
    print(f"  ID: {doc['document_id']}")
    print(f"  Similarity Score: {doc['similarity_score']:.4f}")
    print(f"  Text: {doc['text'][:500]}...")
    print("-"*50)