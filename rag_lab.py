import os
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
import glob
import tiktoken
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


load_dotenv(override=True)
# Model_Name = "gpt-4o-mini"
Model_Name = "gpt-5-nano"
db_name = "chroma_db"
openai_api_key = os.getenv("OPENAI_API_KEY")


# Read the knowledge base
# knowledge_path = "knowledge-base/**/*.md"
# files = glob.glob(knowledge_path)
# entire_knowledge = ""
# for file in files:
#     with open(file, "r", encoding="utf-8") as f:
#         entire_knowledge += f.read()
#         entire_knowledge += "\n\n"
# print("Total Characters in the knowledge base: ", len(entire_knowledge))


# How many tokens in all the docs?
# encoding = tiktoken.encoding_for_model(Model_Name)
# tokens = encoding.encode(entire_knowledge)
# tokens_count = len(tokens)
# print(f"Total tokens for {Model_Name} knowledge base: {tokens_count}")

# Load in knowledgebase using langchain's loaders
print("Loading knowledge base...")
folders = glob.glob("knowledge-base/*")
documents = []
for folder in folders:
    doc_type = os.path.basename(folder)
    loader = DirectoryLoader(folder, glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
    folder_docs = loader.load()
    for doc in folder_docs:
        doc.metadata["doc_type"] = doc_type
        documents.append(doc)
print(f"Loaded {len(documents)} documents from {len(folders)} folders")

# Chunk the documents
print("Chunking documents...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)
print(f"Split {len(documents)} documents into {len(chunks)} chunks")
print(f"First chunk: {chunks[0]}")

# Embed the chunks
print("Embedding chunks...")
# embeddings = OpenAIEmbeddings(model=Model_Name)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
if os.path.exists(db_name):
    Chroma(persist_directory=db_name, embedding_function=embeddings).delete_collection()
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=db_name)
print(f"Database created with {vectorstore._collection.count()} documents")

# Check vector store
# print("Checking vector store...")
# collection_name = vectorstore._collection
# count = collection_name.count()
# sample_embeddings = collection_name.get(limit=1,include=["embeddings"])["embeddings"][0]
# dimension = len(sample_embeddings)
# print(f"There are collection count: {count} in Collection with dimension: {dimension}")

# Query the vector store
print("Querying the vector store...")
query = "Who won IIOTY award?"
docs = vectorstore.as_retriever()
print(f"documents retrieved: {docs}")
results = docs.invoke(query)

# Send the results to the LLM
print("Sending the results to the LLM...")
system_prompt = """You are knowledgeable, friendly and helpful assistant representing company Insurellm. You are aware of full history of company in detail. 
You are an assitant that answers to any question related to company and its products asked by the user. You have below context to answer the questions:
{context}
If you are not sure about the answer, say "I don't know"."""
system_prompt_msg = system_prompt.format(context=results)
llm = ChatOpenAI(model=Model_Name, temperature=0)
messages = [
    SystemMessage(content=system_prompt_msg),
    HumanMessage(content=query)
]
response = llm.invoke(messages)
print(response.content)
