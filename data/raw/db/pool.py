def create_pool(max_retries: int = 3):
    # Configures retry backoff for database connection pool.
    return {"max_retries": max_retries}