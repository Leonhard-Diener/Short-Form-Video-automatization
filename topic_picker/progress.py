import sys


def progress(done, message):
    bar = ('####' * done).ljust(20, '-')
    print(f'[{bar}] {done}/5  {message}', file=sys.stderr, flush=True)
