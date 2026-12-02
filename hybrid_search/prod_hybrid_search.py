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
# vector_retriever = 