import firebase_admin
from firebase_admin import credentials, firestore

from pacs.config import FIREBASE_CREDENTIALS

_db = None


def get_db():
    global _db
    if _db is None:
        try:
            firebase_admin.get_app()
        except ValueError:
            firebase_admin.initialize_app(credentials.Certificate(FIREBASE_CREDENTIALS))
        _db = firestore.client()
    return _db
