import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import requests
import numpy as np

# Page configuration for Streamlit app
st.set_page_config(
    page_title="Space Exploration RAG Explorer",
    page_icon="🚀",
    layout="wide"
)

# Setup local Ollama API endpoints and model names
OLLAMA_CHAT_URL = "http://localhost:11434/v1/chat/completions"
CHAT_MODEL = "llama3.2:3b"

# Loading the embedding model using Streamlit's caching mechanism to avoid reloading on every interaction
@st.cache_resource
def load_embedder():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedder = load_embedder()

# Initializing session state for corpus documents and user query
if "corpus_documents" not in st.session_state:
    st.session_state.corpus_documents = [
        {
            "doc_id": "DOC-01",
            "title": "The James Webb Space Telescope and Infrared Astronomy",
            "content": "The James Webb Space Telescope (JWST) represents a monumental leap in infrared astronomy, engineered to peer deeper into the universe than its predecessor, Hubble. Because the universe is expanding, light from early galaxies is redshifted into the infrared spectrum. JWST has a 6.5-meter gold-coated primary mirror and a tennis-court-sized sunshield to keep its instruments cold at Lagrange Point 2 (L2)."
        },
        {
            "doc_id": "DOC-02",
            "title": "Methods of Detecting Exoplanets",
            "content": "Detecting planets outside our solar system uses indirect methods like Transit Photometry, which measures dips in a star's brightness, and Radial Velocity, which looks for a star's wobble caused by an orbiting planet's gravity."
        },
        {
            "doc_id": "DOC-03",
            "title": "The Habitable Zone and Biosignatures",
            "content": "The habitable zone or Goldilocks zone is the region around a star where liquid water can exist. Astrobiologists look for atmospheric biosignatures like oxygen, ozone, and methane to find signs of potential life."
        },
        {
            "doc_id": "DOC-04",
            "title": "Mars Rover Missions",
            "content": "Rovers like Curiosity and Perseverance explore Mars to look for past evidence of water, ancient river networks, and mineral deposits like clay sulfates in craters like Jezero."
        },
        {
            "doc_id": "DOC-05",
            "title": "Interstellar Space Probes",
            "content": "Voyager 1 and 2 have crossed into interstellar space, but traveling to the nearest star system like Alpha Centauri within a human lifespan would require fast nano-spacecraft pushed by high-powered lasers."
        }
    ]

if "query_text" not in st.session_state:
    st.session_state.query_text = ""

# Function to create FAISS index
def create_index():
    texts = [doc["content"] for doc in st.session_state.corpus_documents]
    embeddings = embedder.encode(texts).astype('float32')
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index

faiss_index = create_index()

# Sidebar for user inputs and settings
st.sidebar.header("Pipeline Settings")
top_k = st.sidebar.slider("Top-K Chunks to Retrieve", min_value=1, max_value=4, value=2)

st.sidebar.markdown("---")
st.sidebar.header("Add New Document")
# Form to add new documents to the dataset, which will be vectorized and added to the FAISS index
with st.sidebar.form("my_form"):
    new_id = st.text_input("Document ID", value=f"DOC-0{len(st.session_state.corpus_documents)+1}")
    new_title = st.text_input("Document Title")
    new_content = st.text_area("Document Content")
    submit_btn = st.form_submit_button("Add to Vector Store")
    
    if submit_btn:
        if new_title != "" and new_content != "":
            new_doc = {"doc_id": new_id, "title": new_title, "content": new_content}
            st.session_state.corpus_documents.append(new_doc)
            st.sidebar.success("Added new document successfully!")
            st.rerun()
        else:
            st.sidebar.error("Please fill out both title and content.")

show_docs = st.sidebar.checkbox("View All Active Corpus Documents")

# Main Streamlit app interface
st.title("🚀 Space Exploration & Exoplanet RAG Explorer")
st.write("Semantic Vector Search & Retrieval-Augmented Generation powered by FAISS, Sentence-Transformers, and local Ollama (Llama 3.2)")

# Show stored documents right below the title area if checkbox is checked
if show_docs:
    st.subheader("Stored Documents")
    for doc in st.session_state.corpus_documents:
        with st.expander(f"{doc['doc_id']} - {doc['title']}:"):
            st.write(doc['content'])
    st.markdown("---")

st.markdown("### Recommended Questions")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("How does JWST work?"):
        st.session_state.query_text = "How does the James Webb Space Telescope utilize infrared technology?"
with col2:
    if st.button("How are exoplanets detected?"):
        st.session_state.query_text = "Explain how transit photometry and radial velocity detect exoplanets."
with col3:
    if st.button("Did Mars have ancient water?"):
        st.session_state.query_text = "What evidence have rovers found regarding water on Mars?"

# User input for custom queries
user_question = st.text_input("Enter your question about space exploration:", value=st.session_state.query_text)
st.session_state.query_text = user_question

if st.button("Ask Your Question", type="primary"):
    if st.session_state.query_text == "":
        st.warning("Please type a query first!")
    else:
        with st.spinner("Searching documents and asking Llama 3.2..."):
            # 1. Encode the user query into a vector using the same embedding model
            query_vector = embedder.encode([st.session_state.query_text]).astype('float32')
            distances, indices = faiss_index.search(query_vector, min(top_k, len(st.session_state.corpus_documents)))
            
            # 2. Display retrieved documents in an expandable format
            retrieved_text = ""
            st.subheader("Retrieved Knowledge Chunks")
            
            for i in range(len(indices[0])):
                idx = indices[0][i]
                score = distances[0][i]
                doc = st.session_state.corpus_documents[idx]
                retrieved_text += doc["content"] + "\n\n"
                
                with st.expander(f"Match {i+1}: {doc['doc_id']} - {doc['title']} (Score: {score:.2f})"):
                    st.write(doc['content'])
            
            # 3. Generate a prompt for the local Ollama LLM using the retrieved context and user query
            prompt = f"Here is some context:\n{retrieved_text}\n\nAnswer this question based only on the context: {st.session_state.query_text}"
            
            try:
                res = requests.post(OLLAMA_CHAT_URL, json={
                    "model": CHAT_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1
                })
                answer = res.json()["choices"][0]["message"]["content"]
            except Exception as e:
                answer = f"Could not connect to Ollama. Make sure it's running locally! Error: {e}"
            
            st.subheader("Grounded AI Answer")
            st.success(answer)