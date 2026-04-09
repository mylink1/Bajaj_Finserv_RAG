# ingest.py
import chromadb
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import os
import shutil
import requests

# --- Configuration ---
# This section defines the core parameters for the ingestion process.
DATA_PATH = "./data"  # Directory where your source documents (PDF, DOCX, EML) are stored.
DB_PATH = "./chroma_db"  # Directory where the vector database will be saved.
COLLECTION_NAME = "policy_docs"  # Name of the collection within ChromaDB.
EMBED_MODEL = "BAAI/bge-base-en-v1.5"  # The embedding model to convert text to vectors.

def main():

    """
    Main function to ingest PDF, DOCX, and EML documents into a ChromaDB vector store.
    This script cleans any old database, loads documents from the data directory (downloading from URL if empty),
    generates embeddings, and stores them for efficient retrieval.
    """
    print("--- Starting Document Ingestion ---")

    # Clean up old database to ensure a fresh start. This is important for hackathons
    # to avoid using stale data from previous runs.
    if os.path.exists(DB_PATH):
        print(f"Removing old database at {DB_PATH}")
        shutil.rmtree(DB_PATH)

    # Ensure the data directory exists.
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Created data directory at {DATA_PATH}.")

   

    # Check if data directory is empty
    data_files = [f for f in os.listdir(DATA_PATH) if os.path.isfile(os.path.join(DATA_PATH, f))]
    if not data_files:
        print("No files found in 'data'. Enter one PDF link per line. Press Enter on an empty line to finish:")
        url_list = []
        while True:
            url = input()
            if not url.strip():
                break
            url_list.append(url.strip())
        if url_list:
            for idx, url in enumerate(url_list, 1):
                try:
                    response = requests.get(url, timeout=30)
                    response.raise_for_status()
                    filename = url.split("/")[-1].split("?")[0]
                    if not filename.lower().endswith(".pdf"):
                        filename = f"downloaded_{idx}.pdf"
                    file_path = os.path.join(DATA_PATH, filename)
                    with open(file_path, "wb") as f:
                        f.write(response.content)
                    print(f"Downloaded PDF to {file_path}")
                except Exception as e:
                    print(f"Failed to download PDF from {url}: {e}")
                    print("Continuing without this file.")
        else:
            print("No URL provided. Continuing without downloading.")



    # Load all supported documents from the data folder.
    print(f"Loading documents from: {DATA_PATH}")
    reader = SimpleDirectoryReader(
        input_dir=DATA_PATH,
        required_exts=[".pdf", ".docx", ".eml", ".txt", ".md", ".xlsx", ".csv", ".pptx", ".html"]
    )
    documents = reader.load_data()

    if not documents:
        print("No documents found in 'data' folder. Please add PDF, DOCX, or EML files.")
        return
    print(f"Successfully loaded {len(documents)} document(s).")

    # Configure ChromaDB as the persistent vector store.
    print(f"Initializing ChromaDB at: {DB_PATH}")
    db = chromadb.PersistentClient(path=DB_PATH)
    chroma_collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # Configure the embedding model. This model is responsible for converting
    # text chunks into numerical vectors for semantic search.
    print(f"Setting up embedding model: {EMBED_MODEL}")
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)

    # Create the index. This is the core step where LlamaIndex takes the documents,
    # splits them into chunks, generates embeddings for each chunk, and stores
    # them in the ChromaDB vector store.
    print("Creating index and storing embeddings... This may take a few minutes.")
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, show_progress=True
    )
    
    print("\n--- Ingestion Complete ---")
    print("Your knowledge base is ready to be queried by the application.")

if __name__ == "__main__":
    main()
