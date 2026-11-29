"""Storage abstraction: Local, S3-compatible, HDFS (optional)."""

from forgellm.storage.base import ObjectInfo, StorageBackend
from forgellm.storage.factory import Location, locate_file, locate_prefix, materialize, parse_uri
from forgellm.storage.local import LocalStorageBackend
from forgellm.storage.publish import (
    COMPLETE_MARKER,
    fetch_directory,
    is_complete,
    publish_directory,
)

__all__ = [
    "COMPLETE_MARKER",
    "LocalStorageBackend",
    "Location",
    "ObjectInfo",
    "StorageBackend",
    "fetch_directory",
    "is_complete",
    "locate_file",
    "locate_prefix",
    "materialize",
    "parse_uri",
    "publish_directory",
]
