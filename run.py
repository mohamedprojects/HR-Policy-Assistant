# Modified from github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot (Apache-2.0); see NOTICE.
import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)