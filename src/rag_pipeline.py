import os
import pickle
from pathlib import Path
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss
import pymupdf

#FAISS: A library that finds "nearest neighbors" of vectors extremely quickly

PAPERS_DIR = Path(__file__).parent.parent / "data" / "papers"
INDEX_DIR = Path(__file__).parent.parent / "data" / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)
FAISS_PATH = INDEX_DIR / "faiss.index"
NODES_PATH = INDEX_DIR / "nodes.pkl"
INDEX_PATH = INDEX_DIR / "index.pkl"

EMBED_MODEL = "BAAI/bge-small-en-v1.5" #Model that takes in text and returns a vector that encodes semantic meaning
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

def _get_embed_model():
    return HuggingFaceEmbedding(model_name=EMBED_MODEL)

def _read_pdf_helper(pdf_path):
    doc = pymupdf.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def index_exists():
    return FAISS_PATH.exists() and NODES_PATH.exists() and INDEX_PATH.exists()

def build_index(pdf_paths: list[str]=None)  -> VectorStoreIndex:
    Settings.embed_model = _get_embed_model()
    Settings.llm = None

    documents = []

    if pdf_paths is None:
        pdf_paths =  PAPERS_DIR.glob("*.pdf")

    for pdf_path in pdf_paths:
        text = _read_pdf_helper(Path(pdf_path))
        documents.append(Document(text=text))


    if len(documents) == 0:
        raise ValueError("No documents were found!  "
                         "Make sure you've already made a valid paper search!")

    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(documents)

    faiss_index = faiss.IndexFlatL2(384) #384 is the embedding dimension of the model

    with open(INDEX_PATH, "wb") as f:
        pickle.dump(faiss_index, f)

    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        show_progress=True,
    )

    faiss.write_index(faiss_index, str(FAISS_PATH))
    with open(NODES_PATH, "wb") as f:
        pickle.dump(nodes, f)

    print(f"{len(nodes)} nodes and {len(documents)} documents have been indexed!")

    return index


def load_index() -> VectorStoreIndex:
    if not index_exists():
        raise FileNotFoundError("Index not found!")

    Settings.embed_model = _get_embed_model()
    Settings.llm = None

    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)

    return index

def retrieve_chunks(query: str, index: VectorStoreIndex, top_k:int=6) -> list[str]:
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)
    excerpt_list = [node.get_content() for node in nodes]
    return excerpt_list
