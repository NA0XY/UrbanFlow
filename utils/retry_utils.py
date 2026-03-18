import time
import random
import functools
import logging

logger = logging.getLogger(__name__)

def retry_with_backoff(retries=5, backoff_in_seconds=1, max_backoff=60, exceptions=(Exception,)):
    """
    Decorator for exponential backoff retries with jitter.

    Args:
        retries (int): Maximum number of retry attempts.
        backoff_in_seconds (int): Initial delay between retries.
        max_backoff (int): Maximum delay between retries.
        exceptions (tuple): Tuple of exceptions to catch and retry on.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            x = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if x == retries:
                        logger.error(f"Retries exhausted for {func.__name__} after {retries} attempts.")
                        raise e

                    # Exponential backoff with jitter
                    sleep_time = min(max_backoff, (backoff_in_seconds * (2 ** x)) + (random.randint(0, 1000) / 1000.0))
                    logger.warning(f"Error in {func.__name__}: {e}. Retrying in {sleep_time:.2f}s... (Attempt {x+1}/{retries})")
                    time.sleep(sleep_time)
                    x += 1
        return wrapper
    return decorator
