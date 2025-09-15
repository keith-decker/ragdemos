#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
A Gentle Introduction to RAG Applications

This script creates a simple RAG (Retrieval-Augmented Generation) system to answer
questions from a PDF document using an open-source model.
"""

# Configuration parameters
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from operator import itemgetter
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import os
import requests

os.environ["OPENAI_API_BASE"] = "http://192.168.1.172:1234/v1"
os.environ["OPENAI_API_KEY"] = "lm-studio"

# Use a plain text file instead of a PDF
TEXT_FILE = "grimmstales.txt"

# We'll be using Llama 3.1 8B for this example.
MODEL = "meta-llama-3.1-8b-instruct"


"""
Loading the text document

Let's start by loading the text file and breaking it down into separate documents.
"""

with open(TEXT_FILE, "r", encoding="utf-8") as f:
    text = f.read()

# Wrap the text in a Document object to be compatible with LangChain splitters
documents = [Document(page_content=text)]

print(f"Loaded text file: {TEXT_FILE}")
print(f"Length of text: {len(text)}")
print("First 500 characters:\n", text[:500])

splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)

"""
Splitting the text into chunks

The text is too long, so let's split it into different chunks.
"""

splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
chunks = splitter.split_documents(documents)
print(f"Number of chunks: {len(chunks)}")
print(f"Length of a chunk: {len(chunks[1].page_content)}")
print("Content of a chunk:", chunks[1].page_content)

"""
Storing the chunks in a vector store

We can now generate embeddings for every chunk and store them in a vector store.
"""


# Custom embedding class for local API, compatible with LangChain


class LocalAPIEmbeddings(Embeddings):
    def __init__(self, model="text-embedding-nomic-embed-text-v1.5", api_url="http://192.168.1.172:1234/v1/embeddings"):
        self.model = model
        self.api_url = api_url

    def embed_documents(self, texts):
        headers = {"Content-Type": "application/json"}
        data = {
            "model": self.model,
            "input": texts
        }
        response = requests.post(self.api_url, headers=headers, json=data)
        response.raise_for_status()
        result = response.json()
        return [item["embedding"] for item in result["data"]]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


embeddings = LocalAPIEmbeddings()
texts = [doc.page_content for doc in chunks]
vectorstore = FAISS.from_texts(texts, embeddings)

"""
Setting up a retriever

We can use a retriever to find chunks in the vector store that are similar to a supplied question.
"""

retriever = vectorstore.as_retriever()
similar_chunks = retriever.invoke(
    "What can you get away with when you only have a small number of users?"
)
print("Similar chunks retrieved:", similar_chunks)

"""
Configuring the model

We'll be using Ollama to load the local model in memory. After creating the model,
we can invoke it with a question to get the response back.
"""


model = ChatOpenAI(model="meta-llama-3.1-8b-instruct", temperature=0)
model_response = model.invoke("Who is the president of the United States?")
print("Raw model response:", model_response)

"""
Parsing the model's response

The response from the model is an `AIMessage` instance containing the answer.
We can extract the text answer by using the appropriate output parser.
We can connect the model and the parser using a chain.
"""


parser = StrOutputParser()

chain = model | parser
parsed_response = chain.invoke("Who is the president of the United States?")
print("Parsed response:", parsed_response)

"""
Setting up a prompt

In addition to the question we want to ask, we also want to provide the model
with the context from the PDF file. We can use a prompt template to define
and reuse the prompt we'll use with the model.
"""


template = """
You are an assistant that provides answers to questions based on
a given context.

Answer the question based on the context. If you can't answer the
question, reply "I don't know".

Be as concise as possible and go straight to the point.

Context: {context}

Question: {question}
"""

prompt = PromptTemplate.from_template(template)
formatted_prompt = prompt.format(
    context="Here is some context", question="Here is a question"
)
print("Formatted prompt:", formatted_prompt)

"""
Adding the prompt to the chain

We can now chain the prompt with the model and the parser.
"""

chain = prompt | model | parser

response = chain.invoke(
    {"context": "Anna's sister is Susan", "question": "Who is Susan's sister?"}
)
print("Response:", response)

"""
Adding the retriever to the chain

Finally, we can connect the retriever to the chain to get the context from the vector store.
"""


chain = (
    {
        "context": itemgetter("question") | retriever,
        "question": itemgetter("question"),
    }
    | prompt
    | model
    | parser
)

"""
Using the chain to answer questions

Finally, we can use the chain to ask questions that will be answered using the PDF document.
"""

questions = [
    "What lesson does the story of \"Hansel and Gretel\" teach about resourcefulness?",
    "Which tale features a character who can spin straw into gold?",
    "In \"The Twelve Dancing Princesses,\" how do the princesses manage to escape each night?"
]

for question in questions:
    print(f"Question: {question}")
    print(f"Answer: {chain.invoke({'question': question})}")
    print("*************************\n")
