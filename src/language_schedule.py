"""Paris compute window used by Slurm submission and the training processes.

Jobs may run on weeknights from 18:05 to 08:00, and from Friday 18:05 straight
through to Monday 08:00. Jobs never start before 18:05.
"""
import argparse
import math
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

PARIS = ZoneInfo('Europe/Paris')
OPEN, CLOSE = time(18, 5), time(8)


def is_allowed(moment):
    moment = moment.astimezone(PARIS)
    if moment.weekday() >= 5:  # Saturday, Sunday
        return True
    if moment.time() < CLOSE:  # Monday-Friday mornings close the previous night
        return True
    return moment.time() >= OPEN


def window_end(moment):
    """Next 08:00 on a weekday: skips Saturday and Sunday mornings."""
    day = moment.date() if moment.time() < CLOSE else moment.date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return datetime.combine(day, CLOSE, PARIS)


def night_window(now=None):
    """(begin, end) of the current window, or of the next one if now is forbidden."""
    now = (now or datetime.now(PARIS)).astimezone(PARIS)
    begin = now if is_allowed(now) else datetime.combine(now.date(), OPEN, PARIS)
    return begin, window_end(begin)


def next_begin(now=None, min_seconds=900):
    """Earliest moment a job can usefully start: now if at least min_seconds of
    the current window remain, else the next 18:05 opening."""
    now = (now or datetime.now(PARIS)).astimezone(PARIS)
    if is_allowed(now):
        end = window_end(now)
        if (end - now).total_seconds() >= min_seconds:
            return now
        return datetime.combine(end.date(), OPEN, PARIS)
    return datetime.combine(now.date(), OPEN, PARIS)


def night_seconds(now=None, end_epoch=None):
    now = (now or datetime.now(PARIS)).astimezone(PARIS)
    if not is_allowed(now):
        raise ValueError('Running is forbidden on weekdays between 08:00 and 18:05 Europe/Paris')
    end = window_end(now)
    return math.floor(min(end.timestamp(), end_epoch or end.timestamp()) - now.timestamp())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['schedule', 'budget', 'next'])
    parser.add_argument('--end-epoch', type=float)
    parser.add_argument('--min-seconds', type=int, default=900, help="'next': minimum useful remaining time")
    args = parser.parse_args()
    if args.action == 'next':
        print(next_begin(min_seconds=args.min_seconds).strftime('%Y-%m-%dT%H:%M:%S'))
    elif args.action == 'schedule':
        begin, end = night_window()
        print(begin.strftime('%Y-%m-%dT%H:%M:%S'), end.strftime('%Y-%m-%dT%H:%M:%S'), int(end.timestamp()))
    else:
        try:
            seconds = night_seconds(end_epoch=args.end_epoch)
        except ValueError as exc:
            parser.error(str(exc))
        if seconds < 600:
            parser.error('Less than ten minutes remain before the night deadline')
        print(seconds)


if __name__ == '__main__':
    main()
