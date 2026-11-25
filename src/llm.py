import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq


GROQ_MODEL = "openai/gpt-oss-20b"
_llm = None


def get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Set it in the environment or project .env file."
            )
        if not api_key.startswith("gsk_"):
            raise ValueError("GROQ_API_KEY should be a Groq key beginning with gsk_.")
        _llm = ChatGroq(
            model=GROQ_MODEL,
            temperature=0,
            reasoning_effort="low",
            api_key=api_key,
        )
    return _llm
