# Modified from github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot (Apache-2.0); see NOTICE.
from typing import TypedDict, List, Literal
from langchain_core.documents import Document
from pydantic import BaseModel, Field

class RouteDecision(BaseModel):
    """The router's answer. The LLM must fill this in exactly."""
    route: Literal["kb", "direct"] = Field(
        description="'kb' for HR questions (leave, pay, benefits, remote work, conduct...) "
                    "and anything else that needs company knowledge; "
                    "'direct' only for greetings, thanks or small talk."
    )

class EvidenceGrade(BaseModel):
    """The grader's verdict on a set of evidence."""
    grade: Literal["good", "weak"] = Field(
        description="'good' only if the evidence is enough to answer the question "
                    "specifically and correctly; otherwise 'weak'."
    )
    
class AgentState(TypedDict, total=False):
    question: str            # the user's original question (never changes)
    current_query: str       # the query we actually search with (may be rewritten)
    route: str               # "kb" or "direct"
    kb_docs: List[Document]  # chunks retrieved from Pinecone
    web_results: str         # text from Tavily web search
    kb_grade: str            # "good" / "weak" for the KB evidence
    web_grade: str           # "good" / "weak" for the web evidence
    answer: str              # the final answer
    source_used: str         # where the answer came from: private_kb / web_search / direct ...
    retry_count: int         # how many rewrites we've done
    trace: List[str]         # human-readable log of every decision
    citations: List[dict]    # sources to show to the user