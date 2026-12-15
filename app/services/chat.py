import time
from app.rag.workflow import run_agent
from app.services.audit import log_query


def answer_question(question: str) -> dict:
    """Run the agent, measure how long it took, and write an audit row."""
    start = time.perf_counter()
    try:
        result = run_agent(question)
    except Exception as exc:
        log_query(question, {}, int((time.perf_counter() - start) * 1000), error=str(exc))
        raise
    log_query(question, result, int((time.perf_counter() - start) * 1000))
    return result