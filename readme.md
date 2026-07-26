# Part 4: LLM-Powered Structured Insight & Retrieval Feature 
This project implements two core modules: **Task 1 (Structured Extraction with Schema Validation for Public Grievances)** and **Task 2 (Retrieval-Augmented Generation Mini-Pipeline for Space Exploration with Streamlit UI/UX)**.

* **Streamlit App Link**:
https://capstone-part-4--llm-and-rag-pipeline-bnepnfjshdeu6xbdg82i5t.streamlit.app/
---

## Project Structure

```text
PART 4/
├── .gitignore                       # Git exclusion rules
├── Complaint_Extraction_Ollama.json # Validated structured output dataset[cite: 3, 5]
├── readme.md                        # Documentation
├── requirments.txt                  # Dependencies Documentation
├── task1_LLM_grievance_redressal.py # Structured extraction script with Pydantic validation
├── task2_RAG_Pipeline.py            # Standalone RAG pipeline demonstration script
└── task2_streamlit_rag.py           # Interactive Streamlit RAG application UI/UX[cite: 4]
```
---


## Task 1: Structured Extraction with Schema Validation (Citizen Grievance Redressal)

### 1. Overview & Dataset
Task 1 implements an automated pipeline designed to ingest unstructured public municipal feedback records, structure them using a local large language model (**Ollama: Llama 3.2:3b**), and validate every output against strict schema rules. The dataset comprises 15 municipal citizen complaints spanning categories like water supply infrastructure, sanitation, street lighting, and road hazards.

### 2. Pydantic Schema Definition
Using `pydantic`, fields are tightly restricted by type and explicit enum sets to prevent hallucinations or malformed records:
* **`grievance_id`**: Standardized tracking string (e.g., `KDMC-GOV-2026-01`).
* **`department`**: Constrained to `Water_Supply`, `Roads_Infrastructure`, `Sanitation`, `Street_Lighting`, or `Electricity`.
* **`urgency`**: Constrained to `Low`, `Medium`, `High`, or `Emergency`.
* **`location_ward`**: Specific street name, zone, or ward.
* **`citizen_sentiment`**: Extracted emotional state descriptor (e.g., Frustrated, Concerned).
* **`summary`**: Concise one-line overview.

### 3. Pipeline Execution & Malformed Fixture Handling
* **Batch Processing**: All 15 records were successfully passed to the local LLM endpoint (`http://localhost:11434/v1/chat/completions`), validated, and exported to `Complaint_Extraction_Ollama.json`.
* **Malformation Handling & Safety Testing**: To prove resilience against corrupt or non-compliant model outputs, a hardcoded malformed fixture (`BAD-ID` with an invalid `Aviation_Department` enum and `Critical` urgency) was fed into the validator. The Pydantic schema successfully caught the mismatch (`ValidationError`), and the pipeline securely blocked and logged the exception without crashing execution.

---

## Task 2: Retrieval-Augmented Generation (RAG) Mini-Pipeline & Streamlit UI/UX

### 1. Corpus Overview
A rich domain-specific corpus consisting of 5 detailed documents (exceeding 2,000 words combined) focused on Space Exploration & Exoplanet Discovery—covering the James Webb Space Telescope (JWST), exoplanet detection methods (transit photometry and radial velocity), habitable zones, Mars rover missions (Curiosity and Perseverance), and interstellar space probe physics.

### 2. Architecture & Tech Stack
* **Embeddings**: Locally generated via Hugging Face's lightweight `sentence-transformers` (`all-MiniLM-L6-v2`).
* **Vector Index**: Built in-memory using **FAISS** (`IndexFlatL2`) for fast and precise semantic distance matching.
* **Generation Engine**: Offline integration with local Ollama running `llama3.2:3b`.
* **Streamlit UI/UX Features**:
  * **Dynamic Document Ingestion**: A sidebar form allowing users to append new custom documents directly to the active vector database on the fly.
  * **Configurable Retrieval Slider**: Dynamic control over Top-$k$ chunk matching (ranging from 1 to 4).
  * **Context Inspector**: Expandable source chunks displaying exact distance scores and source IDs.
  * **Preset Query Buttons**: Instant query-injection shortcuts for common topics (JWST, exoplanets, Mars water).

### 3. Demonstration Query Results
The pipeline was evaluated across 5 core space exploration queries:
1. **Query**: *"How does the James Webb Space Telescope utilize infrared technology and golden mirrors?"*
   * **Retrieved Chunks**: `DOC-01` detailing JWST's primary 6.5-meter gold-coated mirror and redshifted infrared wavelength handling.
   * **Generated Answer**: Grounded overview of infrared observation capabilities and thermal management at Lagrange Point 2 (L2).
2. **Query**: *"Explain how transit photometry and radial velocity detect exoplanets."*
   * **Retrieved Chunks**: `DOC-02` covering indirect stellar observation techniques.
   * **Generated Answer**: Detailed breakdown of brightness dips during transits and Doppler shift wobbles.
3. **Query**: *"What is the Goldilocks zone and what are atmospheric biosignatures?"*
   * **Retrieved Chunks**: `DOC-03` explaining circumstellar habitable zones and chemical markers like methane and oxygen.
   * **Generated Answer**: Synthesis explaining orbital parameters for liquid water and biological activity indicators.
4. **Query**: *"What evidence have rovers like Curiosity and Perseverance found regarding water on Mars?"*
   * **Retrieved Chunks**: `DOC-04` describing geological drillings in Jezero Crater.
   * **Generated Answer**: Summary confirming historical river networks, lakebeds, and clay sulfate deposits.
5. **Query**: *"How do conceptual laser-propelled interstellar probes work?"*
   * **Retrieved Chunks**: `DOC-05` outlining Breakthrough Starshot architectures.
   * **Generated Answer**: Explanation of ultra-lightweight reflective sails pushed by high-powered laser arrays to reach 20% the speed of light.

---

## 3. Setup & Execution Instructions

### Prerequisites
1. Ensure **Python 3.8+** is installed on your local machine.
2. Install and run [Ollama](https://ollama.com/) locally with the required model pulled:
   ```bash
   ollama pull llama3.2:3b
   ```

### Installation
Install the necessary python dependencies via terminal or PowerShell:
```bash
pip install -r requirments.txt
```

### Running the Streamlit App (Task 2)
Launch the interactive web interface using Streamlit:
```bash
streamlit run task2_streamlit_rag.py
```
Open the local browser link provided in your terminal (typically `http://localhost:8501`)

## 4.References & Resources
1. **Official Documentation & Libraries**
* **Streamlit Documentation**: For web application structuring, session state management, and interactive UI/UX components. Available at: https://docs.streamlit.io/
* **Pydantic Documentation**: For data schema definition, type hinting, and robust API output validation. Available at: https://docs.pydantic.dev/  
* **Ollama API Reference**: For local large language model hosting and REST API chat completions endpoint (/v1/chat/completions). Available at: https://github.com/ollama/ollama   
* **Sentence-Transformers (sBERT)**: For generating dense vector embeddings (all-MiniLM-L6-v2). Available at: https://sbert.net/
* **FAISS (Facebook AI Similarity Search)**: For efficient similarity search and in-memory vector clustering (IndexFlatL2). Available at: https://github.com/facebookresearch/faiss

2. **Academic & Class Resources**
* **Class Lectures & Presentations**: Core theoretical foundations and architectural blueprints for Retrieval-Augmented Generation (RAG) pipelines and LLM structured extraction methodologies provided by faculty.

* **Codes Provided by Faculrty**: Reference scripts, pipeline patterns, and debugging demonstrations shared by faculty during lectures .

* **MASAI Recorces**: Project scoping, schema validation best practices, and evaluation metrics shared on LMS.
