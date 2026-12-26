
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq


DEFAULT_MODEL = "openai/gpt-oss-20b"


def get_groq_llm() -> ChatGroq:
    """
    Create a configured Groq chat model.

    API credentials and model selection are loaded from environment
    variables. No API key is hardcoded in the application.
    """

    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Configure it in your .env file."
        )

    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip()

    if not model:
        raise ValueError(
            "GROQ_MODEL cannot be empty."
        )

    return ChatGroq(
        model=model,
        api_key=api_key,
        temperature=0,
        max_retries=2,
        timeout=30,
    )
