from functools import cache
from typing import Any

from neo4j import READ_ACCESS, GraphDatabase

from utils import settings

# Every search and comparison uses a game's user tags up to this rank (genres and features have no rank).
TAG_MAX_RANK = 10


class GraphReader:
    def __init__(self) -> None:
        connection = settings.neo4j_connection()
        self.database_name = connection["database"]
        self.neo4j_driver = GraphDatabase.driver(
            connection["uri"], auth=(connection["user"], connection["password"])
        )

    def close(self) -> None:
        self.neo4j_driver.close()

    def query(self, cypher: str, **params: Any) -> list[Any]:
        with self.neo4j_driver.session(database=self.database_name, default_access_mode=READ_ACCESS) as session:
            return [dict(record) for record in session.run(cypher, **params)]


@cache
def get_graph_reader() -> GraphReader:
    return GraphReader()
