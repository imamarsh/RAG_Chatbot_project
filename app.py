#It just works as python library
import chromadb
client = chromadb.PersistentClient(path="./chroma_db")

#rag_laptop.py
from langchain.community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.ollama import OllamaEmbeddings, OllamaLLM
from langchain.chains import RetrievalQA

# 1. Load the document
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# 2. Split the document into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(documents)

# 3. Create embeddings (via Ollama - runs locally)
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 4. Store the embeddings in a vector store (ChromaDB)
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory="./chroma_db")

# 5. Initialize the language model (Set up Llama via Ollama)
llm = OllamaLLM(model="llama3.2:3b", temperature=0.1)

# 6. Build RAG chain (Retrieval-Augmented Generation)
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever(search_kwargs={"k": 3}), return_source_documents=True)

# 7. Ask a question
def ask(question):
    result = qa_chain.invoke({"query": question})
    print("Answer:", result['result'])
    print("\nSources:")
    for doc in result['source_documents']:
        print(f" - Page {doc.metadata.get('page', '?')}")

# Example usage
ask("What is the main topic of the document?")