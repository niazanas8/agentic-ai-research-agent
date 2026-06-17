from langchain_community.vectorstores import faiss
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

loader = PyPDFLoader("data/agentic_ai_sample_notes.pdf")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_documents(docs)
model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

texts = [
    chunk.page_content
    for chunk in chunks
]

embeddings = model.encode(texts)


dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(
    np.array(embeddings).astype("float32")
)


def retrieve(query: str, top_k: int = 2) -> str:
    query_embedding = model.encode([query])

    D, I = index.search(
        np.array(query_embedding).astype("float32"),
        k=top_k
    )

    results = []

    for idx in I[0]:
        results.append(chunks[idx].page_content)

    return "\n\n".join(results)