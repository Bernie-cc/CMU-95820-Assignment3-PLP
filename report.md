# CMU 95820 Assignment 3 Report  


## Overview  

This project builds a **Personal Learning Portal (PLP)** to help users deeply understand the domain of **quantitative factor investing**, using a **Retrieval-Augmented Generation (RAG)** pipeline enhanced with an interactive Streamlit interface.  

The PLP guides users through modular learning paths covering fundamental, intermediate, and advanced topics in factor investing. It integrates automated document retrieval (ChromaDB), large language model synthesis (Flan-T5), progress tracking, and **system self-reflection**, forming a complete cycle of learning and evaluation.


## Learning Goals  

- **Define and classify** major style factors (value, momentum, size, profitability, investment) based on academic and practitioner definitions.  
- **Explain** the economic rationale and risk-premium intuition behind each factor using textual and graphical evidence.  
- **Apply** Fama-French 3- or 5-factor models to interpret return decomposition and identify factor exposures from sample data or ETF factsheets.  
- **Evaluate** portfolio performance through factor attribution (e.g., Sharpe ratio, alpha, beta).  

Each goal aligns with Bloom’s taxonomy verbs and maps directly to one of the learning modules in the PLP (“Overview”, “Core Factors”, “Advanced Topics”).


## Search Strategy & Source Curation  

The corpus was curated from **authoritative industry and research sources** using naive web search (Google, Bing) and validated for accessibility (PDF download).  

| Title | Source | Type | Relevance |
|-------|---------|------|-----------|
| *Foundations of Factor Investing* | MSCI (2013) | PDF Whitepaper | Theoretical basis and factor construction framework |
| *An Overview of Factor Investing* | Fidelity (2018) | PDF Whitepaper | Practitioner guide to factor rationale and cycle |
| *Guide to Factor Investing in Equity Markets* | Robeco (2018) | PDF Report | Practical implementation, optimization, and case studies |
| *Factor Investing in Practice: A Trustees’ Guide* | Top1000Funds (2014) | PDF Report | Institutional integration and governance perspectives |

All files were processed and chunked into 500-token segments with 100-token overlaps to ensure semantic coherence.  
Embeddings were generated with **`sentence-transformers/all-mpnet-base-v2`**, stored in a **persistent ChromaDB vector database**, and indexed for retrieval.



## RAG Pipeline Implementation  

### System Architecture  

1. **DataIndexer**  
   - Loads and cleans PDFs using PyMuPDF (fallback to PyPDF2).  
   - Splits documents into overlapping text chunks.  
   - Generates embeddings via `HuggingFaceEmbeddings`.  
   - Persists vectors and metadata in ChromaDB.  

2. **NaiveRAG**  
   - Retrieves top-k similar chunks for each query.  
   - Constructs context-aware prompts referencing the retrieved texts.  
   - Generates responses using `google/flan-t5-large`.  
   - Returns citations and similarity scores.  

The full pipeline runs end-to-end via `main.py`, automatically building or loading ChromaDB, and enabling both console-based and interface-based querying.


## Evaluation & Evidence  


### Method: **User Reflection / Feedback (System Self-Reflection)**  

This PLP emphasizes **reflective evaluation** rather than quantitative scoring.  
A dedicated **“System Self-Reflection”** module in the Streamlit interface enables the system to summarize what it has learned from past user interactions.

When the user clicks “Generate Reflection Summary”, the system:  
1. Reads recent Q&A logs (`logs/learning_log.jsonl`).  
2. Aggregates previous questions and answers into a contextual history.  
3. Prompts the LLM (Flan-T5) to produce a self-assessment summarizing:
   - Key financial concepts covered,  
   - Insights gained,  
   - Remaining gaps or uncertainties.  

Example reflection output:  

> “The system has learned the rationale of value, momentum, and quality factors and how they contribute to portfolio diversification.  
> However, deeper understanding of factor timing and risk management still requires more evidence from quantitative studies.”  

Each reflection is saved to `logs/reflection_log.jsonl`, forming an ongoing record of conceptual evolution.  
This approach operationalizes *metacognitive evaluation* — the system’s ability to reflect on i

### Sample Queries, Answers, and Reflections  

#### **Query 1:**  
*“What are the main factors in factor investing?”*  

**Answer (excerpt):**  
> “The main equity style factors are value, momentum, size, quality (profitability), and investment. These capture persistent return premia that have been observed across markets and time.”  

**Learning Reflection:**  
This helped solidify the **taxonomy of core factors**, providing a foundation for later questions about their interactions and applications.

---

#### **Query 2:**  
*“Why do value and momentum factors often behave oppositely?”*  

**Answer (excerpt):**  
> “Value investors buy stocks that have declined in price and are cheap, while momentum investors buy stocks that have been on the rise and should continue to run.”  

**Learning Reflection:**  
This clarified **the economic rationale behind negative correlation**, improving my understanding of **factor diversification** and **portfolio construction principles**.

---

#### **Query 3:**  
*“How does the Fama-French 5-factor model extend the 3-factor model?”*  

**Answer (excerpt):**  
> “The Fama-French model adds profitability and investment factors to the market, size, and BM factors of the FF three-factor model.


**Learning Reflection:**  
This query deepened comprehension of **factor model evolution**, connecting theoretical models with **empirical applications** used in performance attribution.

---

#### **Query 4:**  
*“How do institutional investors implement factor investing in practice?”*  

**Answer (excerpt):**  
> “Robeco considers factor investing as essential for its institutional and other professional clients. Robeco considers factor investing as essential for its institutional and other professional clients. It does extensive research on this matter and supports external research. This external research does not limited to the theory, but includes the challenges investors face when implementing research findings.”  

**Learning Reflection & Analysis:**  
The generated answer exhibits **verbatim repetition** and lacks synthesized reasoning.  
This likely stems from two technical causes:  
1. **Chunk overlap artifact –** the retrieved text came from consecutive pages of the same report, leading the model to echo nearly identical sentences instead of abstracting them.  
2. **LLM prompt limitation –** the model (Flan-T5-Large) focused on surface patterns rather than integrating multiple retrieved passages into a coherent summary.  


## PLP Interface & Learning Experience 
![PLP](./screen\_shoots/PLP_ss.png) 

### 1. **Interactive Streamlit Portal**  
The web interface (`app_plp.py`) provides:  
- **Modular learning tabs** — *Overview*, *Core Factors*, *Advanced Topics*, *Ask Freely*, *Learning Journal*  
- **Free-form Q&A mode** for open exploration  
- **Progress tracking bar** showing completed objectives (`learning_progress.json`)  
- **Automatic logging** of all questions and answers  

### 2. **Learning Journal & Reflection**  
Each Q&A session is saved to `logs/learning_log.jsonl` and displayed chronologically in the “Learning Journal” tab, allowing users to revisit prior learning.  
At the bottom, a **System Self-Reflection** button generates meta-analysis summarizing what has been learned and remaining gaps.  

### 3. **Learning Features Implemented**  
- **Study Module Design**：Each topic corresponds to a structured tab with predefined guiding questions.  
- **Study Progress Bar**：Dynamic completion bar shows % of objectives achieved across modules.  
- **Free Ask Aesssion**：Users can explore beyond predefined paths.  
- **Self Reflection**：System summarizes its cumulative understanding for qualitative evaluation.  




## Limitations and Future Work  

- Current RAG pipeline operates on static PDF corpus; future work may integrate real-time financial data via APIs.  
- Self-Reflection module can be expanded with a *user feedback scoring* system to combine human and model evaluations.  
- Adding a **knowledge graph** (Neo4j) for concept linking (e.g., factor relationships) could qualify as an advanced extension for bonus credit. 

## Conclusion  

This PLP successfully combines **retrieval, synthesis, reflection, and progress tracking** into a coherent learning ecosystem for quantitative investing.  
It demonstrates how RAG-based systems can go beyond question-answering to become adaptive educational tools — capable of **understanding, teaching, and evaluating learning** within a defined financial domain.  

## Github Repository
You can find all code [here](https://github.com/Bernie-cc/CMU-95820-Assignment3-PLP#)



