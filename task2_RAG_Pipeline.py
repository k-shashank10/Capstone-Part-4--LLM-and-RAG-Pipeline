import json
import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer

# 1. Configuration for Local Ollama LLM
OLLAMA_CHAT_URL = "http://localhost:11434/v1/chat/completions"
CHAT_MODEL = "llama3.2:3b"

print("TASK 2: RAG MINI-PIPELINE (SPACE EXPLORATION & EXOPLANETS) ")

# 2. Loading Local Embedding Model using sentence-transformers (all-MiniLM-L6-v2)
print("Loading local embedding model (all-MiniLM-L6-v2)...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Text Corpus of 5 Detailed Documents on Space Exploration
corpus_documents = [
    {
        "doc_id": "DOC-01",
        "title": "The James Webb Space Telescope and Infrared Astronomy",
        "content": """
        The James Webb Space Telescope (JWST) represents a monumental leap in infrared astronomy, engineered to peer deeper into the universe than its predecessor, the Hubble Space Telescope. Because the universe is expanding, light from the earliest forming galaxies and stars is redshifted from ultraviolet and visible wavelengths into the infrared spectrum by the time it reaches Earth. JWST is equipped with a 6.5-meter primary mirror coated in a microscopic layer of gold to optimize reflection of infrared light, alongside a five-layer tennis-court-sized sunshield that keeps its sensitive scientific instruments operating near absolute zero (-266 degrees Celsius). Operating at the Earth-Sun Lagrange Point 2 (L2), roughly 1.5 million kilometers away from Earth, JWST bypasses atmospheric thermal interference, allowing astronomers to capture unprecedented high-resolution imagery of stellar nurseries, protoplanetary disks, and the atmospheric compositions of distant alien worlds.
        """
    },
    {
        "doc_id": "DOC-02",
        "title": "Methods of Detecting Exoplanets: Transit and Radial Velocity",
        "content": """
        Detecting planets orbiting distant stars outside our solar system requires indirect observation techniques due to the immense distance and overwhelming glare of host stars. The two most successful detection methods are the Transit Photometry method and the Radial Velocity (Doppler spectroscopy) method. The transit method measures the tiny, periodic dip in a star's brightness when an exoplanet passes directly between the star and our line of sight; the depth and duration of this light curve reveal the planet's radius and orbital period. Conversely, the radial velocity method detects the gravitational tug of an orbiting planet on its parent star, causing the star to wobble slightly toward and away from Earth. This wobble induces measurable Doppler shifts in the star's spectral lines, enabling astronomers to calculate the planet's mass and orbital eccentricity. Combining both methods allows scientists to determine an exoplanet's bulk density and infer its physical composition.
        """
    },
    {
        "doc_id": "DOC-03",
        "title": "The Habitable Zone and Atmospheric Biosignatures",
        "content": """
        The circumstellar habitable zone—frequently colloquially referred to as the Goldilocks zone—defines the orbital region around a star where conditions are optimal for liquid water to exist on a planet's surface. Neither too close to experience runaway greenhouse vaporization nor too distant to remain perpetually frozen, a planet within this zone holds potential for harboring life. However, habitability extends beyond orbital distance; atmospheric composition plays a vital role. Astrobiologists search for atmospheric biosignatures—chemical combinations that strongly indicate biological activity. Key biosignatures include simultaneous detections of oxygen or ozone paired with reducing gases like methane, which naturally react and neutralize each other unless continuously replenished by biological processes. Furthermore, secondary indicators such as industrial pollutants or artificial nighttime illumination (technosignatures) serve as targets for advanced spectroscopic analysis.
        """
    },
    {
        "doc_id": "DOC-04",
        "title": "Mars Rover Missions and Past Evidence of Ancient Water",
        "content": """
        Mars has long been the primary focal point for robotic exploration due to its history of surface water and potential past habitability. Successive generations of robotic rovers, including Curiosity and Perseverance, have systematically analyzed Martian geology, mineralogy, and atmospheric dynamics. Orbital data and ground-level drilling have confirmed that ancient Mars possessed thick atmospheres, widespread river networks, ancient lakebeds, and mineral deposits such as clay sulfates that form exclusively in the presence of liquid water. The Perseverance rover, operating within Jezero Crater, is actively caching core rock samples designed to be returned to Earth via future Mars Sample Return campaigns. These samples will undergo rigorous laboratory analysis to search for microfossils or molecular biosignatures that could answer whether life ever emerged independently on our neighboring red planet.
        """
    },
    {
        "doc_id": "DOC-05",
        "title": "The Physics and Future of Interstellar Space Probes",
        "content": """
        Reaching interstellar space—the vast expanse between star systems—poses extreme technological challenges due to chemical propulsion speed limitations. While historic probes like Voyager 1 and Voyager 2 have officially crossed the heliopause into interstellar space, it took them over four decades to traverse our outer solar system traveling at roughly 17 kilometers per second. To achieve meaningful interstellar travel within a human lifespan, conceptual architectures like Breakthrough Starshot propose ultra-lightweight nano-spacecraft propelled by high-powered ground-based laser arrays. By shining a multi-gigawatt laser beam onto a reflective sail weighing only a few grams, these probes could theoretically accelerate up to twenty percent the speed of light, reaching the nearest stellar system, Alpha Centauri, within roughly twenty years and transmitting high-resolution data back to Earth.
        """
    }
]

# 3. Prepare Documents for Vectorization
documents = [doc["content"].strip() for doc in corpus_documents]
metadata = corpus_documents

# 4. Generate Document Embeddings and Build FAISS Index
print("Generating document vectors and building FAISS index...")
document_embeddings = embedder.encode(documents, convert_to_numpy=True)
document_embeddings = document_embeddings.astype('float32') # FAISS requires float32

dimension = document_embeddings.shape[1] # 384 for all-MiniLM-L6-v2
faiss_index = faiss.IndexFlatL2(dimension)
faiss_index.add(document_embeddings)

print(f"FAISS index successfully built with {faiss_index.ntotal} document chunks.")

# 5. Define RAG Query Function
def query_faiss_rag(user_query: str, top_k: int = 2):
    print(f"\n" + "="*60)
    print(f"User Query: '{user_query}'")
    print("="*60)
    
    #Encoding the user query into a vector using the same embedding model
    query_vector = embedder.encode([user_query], convert_to_numpy=True).astype('float32')
    
    #Searching for the top_k nearest chunks in FAISS
    distances, indices = faiss_index.search(query_vector, top_k)
    
    retrieved_context = []
    print("\n--- RETRIEVED CORPUS CHUNKS (TOP-K) ---")
    for i in range(top_k):
        idx = indices[0][i]
        score = distances[0][i]
        if idx < len(metadata):
            match = metadata[idx]
            retrieved_context.append(match['content'])
            print(f" [{i+1}] Source Document: {match['doc_id']} - {match['title']} | L2 Distance: {score:.4f}")
            print(f"     Excerpt: {match['content'][:250]}...")

    # 6. Generate Final Answer Using Local Ollama LLM
    context_text = "\n\n".join([f"[{metadata[indices[0][i]]['doc_id']}] {text}" for i, text in enumerate(retrieved_context)])
    
    generation_prompt = f"""
    You are an expert AI research assistant specializing in astronomy and space exploration. 
    Use the following retrieved text corpus excerpts to answer the user's query accurately and professionally.

    Retrieved Excerpts:
    {context_text}

    User Query: "{user_query}"

    Provide a concise, grounded synthesis based strictly on the retrieved source material:
    """

    payload = {
        "model": CHAT_MODEL,
        "messages": [{"role": "user", "content": generation_prompt}],
        "temperature": 0.1,
        "stream": False
    }

    try:
        chat_resp = requests.post(OLLAMA_CHAT_URL, json=payload)
        answer = chat_resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        answer = f"Local generation failed. Ensure Ollama is running. Error: {e}"
    
    print("\n--- FINAL GENERATED LLM ANSWER ---")
    print(answer.strip())

# 7. Run Example Queries
if __name__ == "__main__":
    # Example Query 1
    query_faiss_rag("How does the James Webb Space Telescope utilize infrared technology and golden mirrors?", top_k=2)
    
    # Example Query 2
    query_faiss_rag("Explain how transit photometry and radial velocity detect exoplanets.", top_k=2)
    
    # Example Query 3
    query_faiss_rag("What is the Goldilocks zone and what are atmospheric biosignatures?", top_k=2)
    
    # Example Query 4
    query_faiss_rag("What evidence have rovers like Curiosity and Perseverance found regarding water on Mars?", top_k=2)
    
    # Example Query 5
    query_faiss_rag("How do conceptual laser-propelled interstellar probes work?", top_k=2)