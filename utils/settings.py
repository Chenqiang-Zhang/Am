import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def neo4j_connection() -> dict[str, str]:
    return {
        "uri": os.environ["NEO4J_URI"],
        "user": os.environ["NEO4J_USER"],
        "password": os.environ["NEO4J_PASSWORD"],
        "database": os.environ["NEO4J_DATABASE"],
    }
