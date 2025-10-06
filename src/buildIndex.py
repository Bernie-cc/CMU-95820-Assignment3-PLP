"""
DataIndexer module for the Naive RAG system.

Handles:
1. PDF text extraction
2. Chunking and cleaning
3. Embedding generation
4. Building and saving ChromaDB index
"""

import os
import logging
from tqdm import tqdm
from typing import List, Dict
import fitz  # PyMuPDF
from chromadb import PersistentClient
from chromadb.config import Settings
from langchain_huggingface import HuggingFaceEmbeddings

from utils import clean_text, generate_embeddings

logger = logging.getLogger(__name__)


class DataIndexer:
    """
    Independent data ingestion and indexing component for RAG.
    """

    def __init__(
        self,
        source_dir: str = "./data",
        db_path: str = "./chroma_db",
        collection_name: str = "rag_documents",
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.source_dir = source_dir
        self.db_path = db_path
        self.collection_name = collection_name
        self.model_name = model_name

        self.embedding_model = None
        self.chroma_client = None
        self.collection = None

    # -----------------------
    # Step 1: Load embedding model
    # -----------------------
    def load_embedding_model(self):
        logger.info(f"Loading embedding model: {self.model_name}")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    # -----------------------
    # Step 2: Extract text from PDFs
    # -----------------------
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        text = ""
        try:
            with fitz.open(pdf_path) as doc:
                for page in doc:
                    text += page.get_text()
        except Exception as e:
            logger.warning(f"Failed to read {pdf_path}: {e}")
        return clean_text(text)

    # -----------------------
    # Step 3: Chunk text
    # -----------------------
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start += chunk_size - overlap
        return chunks

    # -----------------------
    # Step 4: Initialize Chroma
    # -----------------------
    def init_chroma(self):
        self.chroma_client = PersistentClient(
            path=self.db_path,
            settings=Settings(anonymized_telemetry=False),
        )
        try:
            self.collection = self.chroma_client.get_collection(self.collection_name)
            logger.info(f"Using existing ChromaDB collection: {self.collection_name}")
        except:
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name, metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Created new ChromaDB collection: {self.collection_name}")

    # -----------------------
    # Step 5: Build Index
    # -----------------------
    def build_index(self):
        """
        Process all PDFs → chunk → embed → add to ChromaDB
        """
        self.load_embedding_model()
        self.init_chroma()

        # Check if collection already has data
        if self.collection.count() > 0:
            logger.info(f"Collection already contains {self.collection.count()} documents. Skipping indexing.")
            return

        pdf_files = [f for f in os.listdir(self.source_dir) if f.lower().endswith(".pdf")]
        logger.info(f"Found {len(pdf_files)} PDF files in {self.source_dir}")

        doc_id = 0

        for pdf in tqdm(pdf_files, desc="Indexing PDFs"):
            path = os.path.join(self.source_dir, pdf)
            text = self.extract_text_from_pdf(path)
            if not text:
                continue

            chunks = self.chunk_text(text)
            logger.info(f"{pdf}: {len(chunks)} chunks created")

            # Generate embeddings for all chunks at once
            if chunks:
                embeddings = self.embedding_model.embed_documents(chunks)
                
                # Prepare data for batch addition
                documents = chunks
                metadatas = [{"source": pdf} for _ in chunks]
                ids = [f"{pdf}_{doc_id + i}" for i in range(len(chunks))]
                
                # Add to ChromaDB with embeddings
                self.collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids,
                    embeddings=embeddings
                )
                
                doc_id += len(chunks)
        logger.info(f"Indexed {doc_id} total chunks across {len(pdf_files)} PDFs.")
        logger.info(f"ChromaDB persisted at {self.db_path}")

    # -----------------------
    #