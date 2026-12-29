import math
import time

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from typing import (
    Callable,
    Generic,
    Hashable,
    TypeVar,
)


K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass(frozen=True)
class CacheEntry(Generic[V]):

    value: V
    expires_at: float


@dataclass(frozen=True)
class CacheStats:

    hits: int
    misses: int
    evictions: int
    expirations: int
    size: int
    max_entries: int

    @property
    def hit_rate(self) -> float:

        total = self.hits + self.misses

        if total == 0:
            return 0.0

        return self.hits / total


class TTLCache(Generic[K, V]):

    def __init__(
        self,
        max_entries: int = 100,
        ttl_seconds: float = 300,
        clock: Callable[[], float] = time.monotonic,
    ):

        if max_entries <= 0:

            raise ValueError(
                "max_entries must be positive"
            )

        if (
            not math.isfinite(ttl_seconds)
            or ttl_seconds <= 0
        ):

            raise ValueError(
                "ttl_seconds must be finite and positive"
            )

        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds

        self._clock = clock

        self._entries: OrderedDict[
            K,
            CacheEntry[V]
        ] = OrderedDict()

        self._lock = Lock()

        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def _remove_expired(
        self,
        now: float,
    ) -> None:

        expired_keys = [

            key

            for key, entry in self._entries.items()

            if entry.expires_at <= now
        ]

        for key in expired_keys:

            del self._entries[key]

            self._expirations += 1

    def get(
        self,
        key: K,
    ) -> V | None:

        with self._lock:

            now = self._clock()

            entry = self._entries.get(key)

            if entry is None:

                self._misses += 1

                return None

            if entry.expires_at <= now:

                del self._entries[key]

                self._expirations += 1
                self._misses += 1

                return None

            # Move accessed entry to the end.
            # This makes it the most recently used.

            self._entries.move_to_end(key)

            self._hits += 1

            # Return a defensive copy so callers
            # cannot modify cached data.

            return deepcopy(entry.value)

    def put(
        self,
        key: K,
        value: V,
    ) -> None:

        if value is None:

            raise ValueError(
                "None cannot be stored in this cache"
            )

        # Copy before inserting so later changes
        # to the original object do not affect the cache.

        stored_value = deepcopy(value)

        with self._lock:

            now = self._clock()

            self._remove_expired(now)

            entry = CacheEntry(
                value=stored_value,
                expires_at=(
                    now + self.ttl_seconds
                ),
            )

            self._entries[key] = entry

            self._entries.move_to_end(key)

            # Remove least recently used entries
            # when maximum capacity is exceeded.

            while (
                len(self._entries)
                > self.max_entries
            ):

                self._entries.popitem(
                    last=False
                )

                self._evictions += 1

    def invalidate(
        self,
        key: K,
    ) -> bool:

        with self._lock:

            if key not in self._entries:

                return False

            del self._entries[key]

            return True

    def clear(self) -> None:

        with self._lock:

            self._entries.clear()

    def stats(self) -> CacheStats:

        with self._lock:

            self._remove_expired(
                self._clock()
            )

            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._entries),
                max_entries=self.max_entries,
            )