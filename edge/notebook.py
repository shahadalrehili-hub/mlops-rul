"""The edge service's notebook: one page per engine, holding that engine's flights so far.

The model reads only the last 30 flights, but it first smooths each sensor (EMA), and the
smoothing depends on the engine's earlier flights. Keeping only 30 flights shifts the
predictions by about 7 flights on average (up to 33), so each page keeps the whole history.
"""
from collections import defaultdict, deque

MAX_FLIGHTS = 1000  # safety limit per engine; C-MAPSS engines fly fewer than 600 flights


class Notebook:
    def __init__(self, max_flights=MAX_FLIGHTS):
        self.pages = defaultdict(lambda: deque(maxlen=max_flights))

    def add(self, message):
        """Write one message on its engine's page and return the page, oldest flight first."""
        page = self.pages[message["engine_id"]]
        page.append(message)
        return list(page)

    def engines(self):
        return len(self.pages)
