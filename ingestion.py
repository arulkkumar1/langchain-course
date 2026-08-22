import asyncio
import os
import ssl
from typing import List
import certifi
from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap

from logger import (Colors, log_info, log_success, log_error, log_warning, log_header)


# configure ssl context to use certifi's certificate bundle
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# Embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=os.environ.get("OPENAI_API_KEY"),
    # show_progress=False,
    chunk_size=50,
    retry_min_seconds=10,
    retry_max_seconds=60,
)
    
#chroma = Chroma(
#    persist_directory=os.environ.get("CHROMA_PERSIST_DIRECTORY", "chroma_db"),
#    embedding_function=embeddings,
#)
PINECONE_INDEX_NAME = "langchain-doc-2025"

vectorstore = PineconeVectorStore(
    index_name=PINECONE_INDEX_NAME,
    embedding=embeddings
)
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_pages=10-0, max_breadth=1000)
tavily_crawl = TavilyCrawl()

async def index_documents(documents: List[Document], batch_size: int = 100):
    """Process documents in batches asynchronously."""
    log_info(f"Indexing {len(documents)} documents into the vector store...", Colors.CYAN)
    log_info(
        f"Using Pinecone index: {PINECONE_INDEX_NAME} with embedding model: {embeddings.model}",
        Colors.CYAN
    )
    #create batches
    batches = [documents[i:i + batch_size] for i in range(0, len(documents), batch_size)]

    log_info(f"Processing {len(batches)} batches of documents...", Colors.CYAN)

    #process each batch asynchronously


    async def add_batch(batch: List[Document], batch_number: int):
        try:
            await asyncio.to_thread(vectorstore.add_documents, batch)
            log_success(
                f"Vector store: Successfully indexed batch {batch_number}/{len(batches)} with {len(batch)} documents."
            )
            return True
        except Exception as e:
            log_error(f"Error indexing batch {batch_number}/{len(batches)}: {e}")
            return False

    tasks = [add_batch(batch, i+1) for i, batch in enumerate(batches)]
    results = await asyncio.gather(*tasks)

    #count successsful batches
    successful = sum(1 for result in results if result)

    if successful == len(batches):
        log_success(f"Successfully indexed all {len(batches)} batches.")
    else:
        log_warning(f"Indexed {successful} out of {len(batches)} batches successfully. Some batches failed.")

async def main():
    """Main async function to run the entire process."""
    log_header("Starting the ingestion process...")

    log_info(
        """TavilyCrawl: Starting to Crawl documentation from https://python.langchain.com""",
        Colors.CYAN
    )
    # Crawl the documentation
    res = tavily_crawl.invoke(
        {
            "url": "https://docs.langchain.com/oss/python/langchain/overview",
            "max_depth": 5,
            "extract_depth": "advanced",
            "instructions": "Crawl the documentation and extract all relevant information."
        }
    )
    all_docs = [
        Document(
            page_content=result.get("raw_content") or "",
            metadata={"source": result.get("url", "")},
        )
        for result in res.get("results", [])
        if (result.get("raw_content") or "").strip()
    ]
    log_success(f"Crawled {len(all_docs)} documents from the website.")

    if not all_docs:
        log_warning("No crawl content returned, skipping indexing.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""],
    )
    split_docs = splitter.split_documents(all_docs)
    log_info(f"Split into {len(split_docs)} chunks.", Colors.CYAN)

    await index_documents(split_docs, batch_size=100)
    log_success("Ingestion completed.")




    
if __name__ == "__main__":
    asyncio.run(main())