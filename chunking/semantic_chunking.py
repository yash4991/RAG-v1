"""Compare recursive chunking vs semantic chunking for retrieval.

Both chunkers split the same handbook text. Each set of chunks goes into its
own Chroma vector store (same Gemini embedding model), then the same test
questions are run against both so you can compare what each one retrieves.
"""

import time

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


class RetryOnQuotaEmbeddings(Embeddings):
    """Wraps an embedding model and waits/retries when the Gemini free tier
    per-minute quota (100 embed requests/min) is used up, instead of crashing."""

    def __init__(self, inner: Embeddings, retries: int = 3, wait_seconds: int = 60):
        self.inner = inner
        self.retries = retries
        self.wait_seconds = wait_seconds

    def _call(self, fn, arg):
        for attempt in range(self.retries + 1):
            try:
                return fn(arg)
            except GoogleGenerativeAIError as e:
                if "RESOURCE_EXHAUSTED" not in str(e) or attempt == self.retries:
                    raise
                print(f"  (free-tier rate limit hit, waiting {self.wait_seconds}s and retrying...)")
                time.sleep(self.wait_seconds)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._call(self.inner.embed_documents, texts)

    def embed_query(self, text: str) -> list[float]:
        return self._call(self.inner.embed_query, text)


embeddings = RetryOnQuotaEmbeddings(GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"))

# Test data: an internal handbook covering several unrelated topics.
# Each topic needs several sentences to answer a question about it fully.
text = """
Acme Robotics Employee Handbook.

Remote work policy. Employees may work remotely up to three days per week after completing their probation period. Remote days must be agreed with your manager at least one week in advance and recorded in the HR portal. Everyone is expected to be reachable on chat between 10am and 4pm in their local time zone. The company provides a one-time home office allowance of 500 dollars for a desk, chair or monitor. Employees who work fully remote must visit the office at least once per quarter for team planning.

Expense reimbursement. Business expenses are reimbursed through the Expensify app within 30 days of the purchase. Every claim needs an itemised receipt; card statements alone are not accepted. Meals during business travel are covered up to 60 dollars per day, and alcohol is never reimbursed. Flights longer than six hours may be booked in premium economy, while shorter flights must be economy class. Claims above 1000 dollars need written approval from a department director before submission.

Information security. Passwords must be at least 14 characters long and are rotated every 180 days. Multi-factor authentication is mandatory for email, source code and the HR portal. Lost or stolen laptops must be reported to the security team within one hour by calling the 24/7 hotline at extension 4444. Company data may never be stored on personal USB drives or personal cloud accounts. Suspicious emails should be forwarded to phishing@acme.example instead of being opened.

Paid time off. Full-time employees receive 25 days of paid vacation per year, plus public holidays. Up to five unused vacation days can be carried over into the first quarter of the next year; any remaining days are lost. Sick leave is separate from vacation and does not require a doctor's note for absences of up to three days. Parents receive 16 weeks of fully paid parental leave, which can be taken any time within the first year after birth or adoption.

Onboarding. New hires spend their first week on orientation, which covers company history, product demos and safety training for the robotics lab. Each new hire is paired with an onboarding buddy from a different team for their first three months. Laptops are shipped to remote hires five working days before their start date. The probation period lasts six months, and a formal review with the manager happens at the end of month three and month six.

Robotics lab safety. Safety glasses and closed-toe shoes are required at all times inside the robotics lab. Robot arms must be put in lockout mode before anyone enters the working cell. Only staff who have passed the annual safety certification may operate the heavy-payload arms. Any injury, however minor, must be logged in the incident tracker before the end of the shift.
""".strip()

# Each test question lists the facts a complete answer must contain.
# A retriever scores higher when its top chunks contain more of them.
TEST_QUERIES = [
    {
        "question": "What are the rules for working from home?",
        "expected": ["three days", "one week in advance", "10am and 4pm", "500 dollars", "once per quarter"],
    },
    {
        "question": "What can I get reimbursed when I travel for work?",
        "expected": ["itemised receipt", "60 dollars", "alcohol", "premium economy", "1000 dollars"],
    },
    {
        "question": "What should I do if my laptop is stolen?",
        "expected": ["within one hour", "extension 4444"],
    },
    {
        "question": "How much vacation do I get and can I carry it over?",
        "expected": ["25 days", "five unused vacation days", "first quarter", "remaining days are lost"],
    },
    {
        "question": "What happens during my first months as a new employee?",
        "expected": ["orientation", "onboarding buddy", "six months", "month three"],
    },
    {
        "question": "What safety rules apply in the robotics lab?",
        "expected": ["safety glasses", "lockout mode", "safety certification", "incident tracker"],
    },
]

TOP_K = 2


def recursive_chunks(source: str) -> list[Document]:
    # Fixed-size chunks: splits on paragraphs, then lines, then sentences,
    # then words, until every chunk fits in chunk_size characters.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",  # keep the ". " on the sentence it ends
    )
    return splitter.create_documents([source], metadatas=[{"method": "recursive"}])


def semantic_chunks(source: str) -> list[Document]:
    # Meaning-based chunks: embeds every sentence and cuts where the meaning
    # of neighbouring sentences changes most (top 20% of the gaps).
    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=80,
    )
    return splitter.create_documents([source], metadatas=[{"method": "semantic"}])


def build_store(name: str, docs: list[Document]) -> Chroma:
    # In-memory store (no persist_directory), one collection per chunking method.
    return Chroma.from_documents(documents=docs, embedding=embeddings, collection_name=name)


def show_chunks(label: str, docs: list[Document]) -> None:
    sizes = [len(d.page_content) for d in docs]
    print(f"\n{'=' * 80}\n{label}: {len(docs)} chunks, sizes {sizes}\n{'=' * 80}")
    for i, d in enumerate(docs, start=1):
        print(f"\n--- Chunk {i} ({len(d.page_content)} chars) ---\n{d.page_content}")


def coverage(retrieved: list[Document], expected: list[str]) -> list[str]:
    combined = " ".join(d.page_content for d in retrieved).lower()
    return [fact for fact in expected if fact.lower() in combined]


def preview(content: str, width: int = 110) -> str:
    flat = " ".join(content.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def compare(stores: dict[str, Chroma]) -> None:
    # Two scores per method:
    #   top-1: facts in the single best chunk (is one chunk a complete answer?)
    #   top-k: facts across the top TOP_K chunks (what the LLM would receive)
    top1 = {name: 0 for name in stores}
    topk = {name: 0 for name in stores}
    total_expected = sum(len(q["expected"]) for q in TEST_QUERIES)

    print(f"\n{'#' * 80}\nRETRIEVAL COMPARISON (top {TOP_K} chunks per query)\n{'#' * 80}")
    for q in TEST_QUERIES:
        n = len(q["expected"])
        print(f"\nQ: {q['question']}")
        for name, store in stores.items():
            results = store.similarity_search(q["question"], k=TOP_K)
            found_1 = coverage(results[:1], q["expected"])
            found_k = coverage(results, q["expected"])
            missing = [f for f in q["expected"] if f not in found_k]
            top1[name] += len(found_1)
            topk[name] += len(found_k)

            print(f"  [{name}] top-1: {len(found_1)}/{n}  top-{TOP_K}: {len(found_k)}/{n}"
                  + (f"  missing: {missing}" if missing else ""))
            for r in results:
                print(f"      - ({len(r.page_content)} chars) {preview(r.page_content)}")

    print(f"\n{'#' * 80}\nSUMMARY ({total_expected} expected facts in total)\n{'#' * 80}")
    print(f"  {'method':<10} {'top-1 chunk':>14} {f'top-{TOP_K} chunks':>14}")
    for name in stores:
        print(f"  {name:<10} {top1[name]:>6}/{total_expected} ({top1[name] / total_expected:>4.0%})"
              f" {topk[name]:>6}/{total_expected} ({topk[name] / total_expected:>4.0%})")


if __name__ == "__main__":
    recursive_docs = recursive_chunks(text)
    semantic_docs = semantic_chunks(text)

    show_chunks("RECURSIVE CHUNKING", recursive_docs)
    show_chunks("SEMANTIC CHUNKING", semantic_docs)

    stores = {
        "recursive": build_store("recursive_chunks", recursive_docs),
        "semantic": build_store("semantic_chunks", semantic_docs),
    }
    compare(stores)
