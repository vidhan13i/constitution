from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


print("All imports working ✅")
# Load PDF
loader = PyPDFLoader("constitution_of_india.pdf")
documents = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

# Embeddings
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Store in Chroma
db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory="db"
)

print(f"Stored {len(chunks)} chunks in Chroma DB ✅")


print(f"Stored {len(chunks)} chunks in Chroma DB")