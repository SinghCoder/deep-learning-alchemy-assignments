"""Types shared by JSON-backed assignment data and metadata."""

from typing import TypeAlias


# A JSON scalar or recursively nested JSON collection.
JSONValue: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | list["JSONValue"]
    | dict[str, "JSONValue"]
)
# One JSON object with string keys.
JSONObject: TypeAlias = dict[str, JSONValue]
