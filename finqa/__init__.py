"""Question answering over annual reports, with citations and a benchmark."""

from .index import Hit, Index, Segment, load_segments
from .qa import Answer, answer

__all__ = ["Answer", "Hit", "Index", "Segment", "answer", "load_segments"]
