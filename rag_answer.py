import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv(override=True)
LLM_MODEL = "gpt-5-nano"
# Use absolute path relative to this file's location
DB_NAME = str(Path(__file__).parent / "chroma_db")
API_KEY = os.getenv("OPENAI_API_KEY")
RETRIEVER_K = 5

system_prompt = """You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
If relevant, use the given context to answer any question.
If you don't know the answer, say so.
Context:
{context}
"""


embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
retriever = vectorstore.as_retriever()
llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

# Retrienve relevent context documents for a question
def fetch_context(question: str) -> list[Document]:
    return retriever.invoke(question, k=RETRIEVER_K)

def answer_question(question: str) -> str:
    context = fetch_context(question)
    system_prompt_msg = system_prompt.format(context=context)
    messages = [
        SystemMessage(content=system_prompt_msg),
        HumanMessage(content=question)
    ]
    response = llm.invoke(messages)
    return response.content

# Query the vector store
# print("Querying the vector store...")
# query = "Who won IIOTY award?"
# results = fetch_context(query)
# print(f"results: {results}")
# docs = vectorstore.as_retriever()
# print(f"documents retrieved: {docs}")
# results = docs.invoke(query)

# # Send the results to the LLM
# print("Sending the results to the LLM...")
# system_prompt = """You are knowledgeable, friendly and helpful assistant representing company Insurellm. You are aware of full history of company in detail. 
# You are an assitant that answers to any question related to company and its products asked by the user. You have below context to answer the questions:
# {context}
# If you are not sure about the answer, say "I don't know"."""
# system_prompt_msg = system_prompt.format(context=results)
# llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
# messages = [
#     SystemMessage(content=system_prompt_msg),
#     HumanMessage(content=query)
# ]
# response = llm.invoke(messages)
# print(response.content)
