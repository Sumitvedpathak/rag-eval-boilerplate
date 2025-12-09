import os
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
import glob
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


load_dotenv(override=True)
# Model_Name = "gpt-4o-mini"
LLM_MODEL = "gpt-5-nano"
DB_NAME = "chroma_db"
KNOWLEDGE_BASE = Path(__file__).parent / "knowledge-base"
API_KEY = os.getenv("OPENAI_API_KEY")

# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


# Load in knowledgebase using langchain's loaders
def load_knowledge_base(folder=None):
    if folder is None:
        folder = KNOWLEDGE_BASE
    folder = Path(folder)
    print("Loading knowledge base...")
    folders = glob.glob(str(folder / "*"))
    print(f"Folders: {len(folders)}")
    documents = []
    for folder_path in folders:
        doc_type = os.path.basename(folder_path)
        loader = DirectoryLoader(folder_path, glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
        folder_docs = loader.load()
        for doc in folder_docs:
            doc.metadata["doc_type"] = doc_type
            documents.append(doc)
    print(f"Documents loaded successfully - {len(documents)} documents")
    return documents

# Chunk the documents
def create_chunks(documents):
    print("Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"Chunks created successfully - {len(chunks)} chunks")
    return chunks

# Embed the chunks
def create_embeddings(chunks):
    print("Embedding chunks...")
    if os.path.exists(DB_NAME):
        Chroma(persist_directory=DB_NAME, embedding_function=embeddings).delete_collection()
    
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_NAME)

    dimensions = len(vectorstore._collection.get(limit=1,include=["embeddings"])["embeddings"][0])    

    print(f"Database created successfully with {vectorstore._collection.count()} vectors of dimension {dimensions}")
    return vectorstore

docs = load_knowledge_base()
chunks = create_chunks(docs)
embeddings = create_embeddings(chunks)