from collections import defaultdict, deque

MAX_FLIGHTS = 1000


class Notebook:
    def __init__(self, max_flights=MAX_FLIGHTS):
        self.pages = defaultdict(lambda: deque(maxlen=max_flights))

    def add(self, message):
        page = self.pages[message["engine_id"]]
        page.append(message)
        return list(page)

    def engines(self):
        return len(self.pages)
