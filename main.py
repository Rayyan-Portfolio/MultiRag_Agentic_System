"""API entrypoint: ``uvicorn main:app``.

The application is defined in :mod:`multirag.serving.app`.
"""
from multirag.serving.app import app  # noqa: F401
