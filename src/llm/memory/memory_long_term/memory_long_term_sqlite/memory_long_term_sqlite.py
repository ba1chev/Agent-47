from json import loads
from sqlite3 import Connection, connect

from src.llm.message.message_base import MessageBase
from src.llm.message.message_factory.message_factory import MessageFactory
from src.llm.memory.memory_long_term.memory_long_term_base import MemoryLongTermBase


class MemoryLongTermSQLite(MemoryLongTermBase):
    """Long term memory that keeps messages in a local SQLite database.
    Each message is stored as JSON under its id, and the message factory turns it back into the right class.
    Adding a message with an id that is already stored replaces the old version.
    Messages are returned in the order they were first added.
    A clone opens its own connection to the same database file, so both see the same messages."""

    def __init__(self, database_path: str = "memory.sqlite") -> None:
        super().__init__()
        self._trace.start(f"Opening the database {database_path}")
        self._database_path: str = database_path
        self._connection: Connection = connect(database_path)
        self._connection.execute("CREATE TABLE IF NOT EXISTS messages (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self._trace.end("The database is open and has the messages table")

    def add(self, message: MessageBase) -> None:
        self._trace.start(f"Saving the {message.type.value} message {message.id}", message = message)
        with self._connection:
            self._connection.execute(
                "INSERT INTO messages (id, data) VALUES (?, ?) ON CONFLICT (id) DO UPDATE SET data = excluded.data",
                (message.id, message.model_dump_json())
            )
        self._trace.end(f"The message is saved in {self._database_path}")

    def get_messages(self) -> list[MessageBase]:
        self._trace.start(f"Loading every message from {self._database_path}")
        rows = self._connection.execute("SELECT data FROM messages ORDER BY rowid").fetchall()
        messages = [MessageFactory().create(loads(row[0])) for row in rows]
        self._trace.end(f"Loaded {len(messages)} messages")
        return messages

    def clone(self) -> MemoryLongTermSQLite:
        return MemoryLongTermSQLite(self._database_path)
