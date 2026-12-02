from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from dotenv import load_dotenv

load_dotenv()

embeddings_model = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001')

document = [
    
    Document(
        page_content='Product SKU-7742X is our flagship router. It supports '
                     'gigabit speeds and advanced QoS features.',
        metadata={'type': 'product'}
    ),
    Document(
        page_content='For network connectivity issues, first check the '
                     'ethernet cables and router status lights.',
        metadata={'type': 'troubleshoot'}
    ),
    Document(
        page_content='Error code E_CONN_REFUSED indicates the server '
                     'rejected the connection. Check firewall settings.',
        metadata={'type': 'error'}
    ),
    Document(
        page_content='The authentication process requires valid credentials. '
                     'Use OAuth2 for secure API access.',
        metadata={'type': 'auth'}
    ),
    Document(
        page_content='Router configuaration guide: Access the admin panel '
                     'at 192.168.1.1 to modify settings.',
        metadata={'type': 'config'}
    ),
    Document(
        page_content='WCAG 2.1 compliance requires all images to have '
                     'alt text and sufficient color contrast.',
        metadata={'type': 'compliace'}
    ),
]


print(f'Loaded {len(document)} documents')


# Create a vector store
vectorstore = Chroma.from_documents(
    document,
    embeddings_model,
    collection_name='hybrid_test'
)

# Create a vector retriever
vector_retriever = vectorstore.as_retriever(
    search_kwargs={'k':3}
)

print('vector retriever ready!')

# Create a BM25 retriever
# It works on the raw text so we just pass raw text and not the embedding or vector store
bm25_retriever = BM25Retriever.from_documents(
    document,
    k=3
    )

print('BM25 retriever ready!')

# Create an ensemble retriever
ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.5,0.5]
)

print('Ensemble/Hybrid retriever ready!')


#Hybrid Search

query = 'How to configure the router settings?'

print(f'Query: {query}')

# Retrieve documents using the ensemble retriever
ensemble_docs = ensemble_retriever.invoke(query)
print(f'\nHybrid Search: Found {len(ensemble_docs)} documents')
print(ensemble_docs)

def test_query(query, name, retriever):
    '''Test a query and show results'''
    results = retriever.invoke(query)
    print(f'\n{name} Results')
    for i, doc in enumerate(results):
        print(f'Score {i}: {doc.page_content}\n{doc.metadata}\n')

# Test queries
queries = [
    'SKU-7742X specifications',
    'E_CONN_REFUSED error',
    'How do I authenticate',
    'WCAG compliance'
    'router configuration',
]

for query in queries:
    print(f'Query: {query}')
    test_query(query, 'Vector Search', vector_retriever)
    test_query(query, 'BM25 Search', bm25_retriever)
    test_query(query, 'Hybrid Search', ensemble_retriever)