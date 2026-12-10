
"""
CM5 Technical Documentation Assistant
Application entry point.
"""

from app.database import initialize_database
from app.frontend import main


if __name__ == "__main__":

    # Safe initialization:
    # Uses CREATE TABLE IF NOT EXISTS and CREATE INDEX IF NOT EXISTS.
    # Does not delete conversations, reviews, or checkpoint records.

    initialize_database()

    main()
