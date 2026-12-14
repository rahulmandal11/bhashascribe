class SessionManager:
    """Caps concurrent live sessions; each one keeps a CPU core busy re-decoding."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.active = 0

    def try_acquire(self) -> bool:
        # Only touched from the event loop thread, so a plain counter is enough.
        if self.active >= self.limit:
            return False
        self.active += 1
        return True

    def release(self) -> None:
        self.active = max(0, self.active - 1)
