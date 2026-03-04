from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline

from src.vectorstore import FaissVectorStore

from src.search import RAGSearch
 
## Example Usage
# if __name__ == "__main__":
#     docs = load_all_documents("data")
#     print(docs)

# if __name__ == "__main__":
#     docs = load_all_documents("data")
#     chunks= EmbeddingPipeline().chunk_documents(docs)
#     chunkvectors = EmbeddingPipeline().embed_chunks(chunks)



#     print(chunkvectors)

if __name__ == "__main__":
    docs = load_all_documents("data")
    store=FaissVectorStore("faiss_store")
    #store.build_from_documents(docs)
    store.load()
    #print(store.query("What is python basics sample chapters?", top_k=3))

    rag_search =RAGSearch()
    query = "What is python basics sample Chapter?"
    summary = rag_search.search_and_summarize(query, top_k = 3)
    print("Summary:", summary)