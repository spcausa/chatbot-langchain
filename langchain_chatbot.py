import json
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# Step 1: Load your scraped content
with open("page_data.json", "r") as f:
    page_data = json.load(f)

content = page_data.get("content", "")
if not content.strip():
    print("⚠️ No content found in page_data.json. Please re-run scraper.py with a valid URL.")
    exit()

print("📄 Loaded page content from:", page_data["url"])

# Step 2: Split text into manageable chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", "!", "?", " "]
)
chunks = text_splitter.split_text(content)
print(f"✂️ Split into {len(chunks)} chunks")

# Step 3: Create embeddings and store them in FAISS
print("⚙️ Creating embeddings (this may take ~20–40 seconds)...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")  # embedding model bundled with Ollama
vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
print("💾 Embeddings stored in FAISS memory index")

# Step 4: Initialize Ollama model (you can replace with any supported local model)
llm = Ollama(model="llama3")

# Step 5: Build the retrieval-based QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    chain_type="stuff"
)

# Step 6: Interactive chat loop
print("\n🤖 LangChain Chatbot Ready! (using Ollama local model)")
print("Type 'exit' to quit.\n")

while True:
    query = input("Ask a question: ")
    if query.lower() in ["exit", "quit", "q"]:
        print("👋 Goodbye!")
        break

    print("💬 Thinking...\n")
    result = qa_chain.invoke({"query": query})   # modern API (no warning)
    answer = result["result"] if "result" in result else result
    print("🧠 Answer:", answer)
    print("-" * 60)
