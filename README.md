# Factor Investing RAG System

A Retrieval-Augmented Generation (RAG) system designed for quantitative investing and factor models analysis. This system processes PDF documents about factor investing and provides intelligent answers to questions about financial concepts.

## Features

- **PDF Document Processing**: Extracts and processes text from PDF files about factor investing
- **Vector Search**: Uses ChromaDB for efficient similarity search across document chunks
- **Intelligent Q&A**: Powered by Google's Flan-T5 model for generating contextual responses
- **Configurable System**: Easy-to-modify configuration for different models and parameters
- **Batch Processing**: Efficient processing of multiple PDF documents
- **Similarity Scoring**: Provides relevance scores for retrieved documents

## 📁 Project Structure

```
CMU-95820-Assignment3-PLP/
├── src/
│   ├── main.py              # Main execution script
│   ├── buildIndex.py        # PDF processing and indexing
│   ├── RAG.py              # RAG system implementation
│   ├── utils.py            # Utility functions
│   └── app_plp.py          # Additional application logic
├── data/                   # PDF documents directory
│   ├── Factor-investing-in-practice.pdf
│   ├── Fama-French_JFE93.pdf
│   └── ... (other PDF files)
├── config.json             # System configuration
├── prompts.json            # Prompt templates
├── chroma_db/              # Vector database storage
└── logs/                   # Log files
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd CMU-95820-Assignment3-PLP
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your PDF documents**:
   - Place your PDF files in the `data/` directory
   - The system will automatically process all PDF files in this directory

## Quick Start

1. **Run the system**:
   ```bash
   python src/main.py
   ```

2. **Build the PLP Interfac**
   ```bash
   streamlit run src/app_plp.py
   ```

---

**Note**: This system is designed for educational and research purposes in quantitative finance. Always verify information with authoritative sources before making investment decisions.