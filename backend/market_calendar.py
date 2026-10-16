"""Small, dependency-free US equity session calendar.

It covers full-day NYSE holidays and uses America/New_York for the date
boundary. Daily simulations do not need early-close times, so early closes
are intentionally not treated as separate sessions.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache


def _observed(day: date) -> date:
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    current = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year + 1, 1, 1) - timedelta(days=1)
    return current - timedelta(days=(current.weekday() - weekday) % 7)


def _good_friday(year: int) -> date:
    # Anonymous Gregorian computus; sufficient for the supported market dates.
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day) - timedelta(days=2)


@lru_cache(maxsize=32)
def nyse_holidays(year: int) -> frozenset[date]:
    days = {
        _observed(date(year, 1, 1)),
        _nth_weekday(year, 1, 0, 3),       # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),       # Washington's Birthday
        _good_friday(year),
        _last_weekday(year, 5, 0),         # Memorial Day
        _observed(date(year, 6, 19)),      # Juneteenth (NYSE since 2022)
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),       # Labor Day
        _nth_weekday(year, 11, 3, 4),      # Thanksgiving
        _observed(date(year, 12, 25)),
    }
    if year < 2022:
        days.discard(_observed(date(year, 6, 19)))
    return frozenset(days)


def is_nyse_session(day: date) -> bool:
    return day.weekday() < 5 and day not in nyse_holidays(day.year)


def next_nyse_session(day: date) -> date:
    candidate = day + timedelta(days=1)
    while not is_nyse_session(candidate):
        candidate += timedelta(days=1)
    return candidate


def sessions_between(start_exclusive: date, end_inclusive: date) -> int:
    count = 0
    current = start_exclusive + timedelta(days=1)
    while current <= end_inclusive:
        if is_nyse_session(current):
            count += 1
        current += timedelta(days=1)
    return count
