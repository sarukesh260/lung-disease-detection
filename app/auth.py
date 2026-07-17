"""
auth.py
=======
Handles user signup/login, backed by MongoDB Atlas (cloud-hosted, free tier).

SECURITY BASICS (why the code below is written this way):
------------------------------------------------------------
- We NEVER store plain-text passwords. `bcrypt` hashes each password with a
  random "salt" before storing it, and hashing is one-way (can't be reversed
  to recover the original password, even by us). Login just re-hashes the
  entered password the same way and compares hashes.
- The MongoDB connection string contains a username/password for your
  DATABASE (not your app's users) -- it must NEVER be hardcoded into a file
  that gets pushed to GitHub/Hugging Face. We read it from an environment
  variable / "secret" instead. See DEPLOYMENT.md for how to set this.
"""

import os
import datetime

import bcrypt
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, DuplicateKeyError


def _get_mongo_uri():
    """
    Looks for the MongoDB connection string in two places, in order:
      1. The MONGODB_URI environment variable (used automatically on
         Hugging Face Spaces, where "Repository secrets" are injected as
         env vars).
      2. Streamlit's local secrets file (app/.streamlit/secrets.toml) --
         more reliable for local development than a terminal `set` command,
         which only applies to one specific terminal session and is easy to
         lose track of.
    """
    uri = os.environ.get("MONGODB_URI")
    if uri:
        return uri
    try:
        import streamlit as st
        return st.secrets.get("MONGODB_URI")
    except Exception:
        return None


def get_db():
    """
    Connects to MongoDB Atlas using a connection string from an environment
    variable or Streamlit secrets file (see _get_mongo_uri above). Returns
    the 'users' collection.
    """
    uri = _get_mongo_uri()
    if not uri:
        raise RuntimeError(
            "MongoDB connection string not found. Either set the MONGODB_URI "
            "environment variable, or create app/.streamlit/secrets.toml "
            "with MONGODB_URI = \"...\". See DEPLOYMENT.md."
        )
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")  # fail fast with a clear error if unreachable
    db = client["lung_classifier"]  # database name (created automatically)
    users = db["users"]
    users.create_index("username", unique=True)  # enforce no duplicate usernames
    return users


def signup(username: str, password: str, email: str = "") -> tuple[bool, str]:
    """
    Registers a new user. Returns (success, message).
    """
    username = username.strip().lower()
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    try:
        users = get_db()
    except (RuntimeError, ConnectionFailure) as e:
        return False, f"Could not reach the database: {e}"

    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())

    try:
        users.insert_one({
            "username": username,
            "email": email.strip(),
            "password_hash": password_hash,
            "created_at": datetime.datetime.utcnow(),
        })
        return True, "Account created. You can now log in."
    except DuplicateKeyError:
        return False, "That username is already taken."


def login(username: str, password: str) -> tuple[bool, str]:
    """
    Verifies credentials. Returns (success, message).
    """
    username = username.strip().lower()

    try:
        users = get_db()
    except (RuntimeError, ConnectionFailure) as e:
        return False, f"Could not reach the database: {e}"

    user = users.find_one({"username": username})
    if user is None:
        return False, "No account with that username."

    if bcrypt.checkpw(password.encode("utf-8"), user["password_hash"]):
        return True, "Login successful."
    return False, "Incorrect password."


def get_prediction_history(username: str, limit: int = 20) -> list:
    """
    Returns the most recent predictions for this user, newest first.
    """
    try:
        users = get_db()
        cursor = users.database["predictions"].find(
            {"username": username}
        ).sort("timestamp", -1).limit(limit)
        return list(cursor)
    except (RuntimeError, ConnectionFailure):
        return []


def log_prediction(username: str, predicted_class: str, confidence: float):
    """
    OPTIONAL: records a prediction history entry for the logged-in user.
    Call this from app.py after a prediction if you want a history feature.
    """
    try:
        users = get_db()
        users.database["predictions"].insert_one({
            "username": username,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "timestamp": datetime.datetime.utcnow(),
        })
    except (RuntimeError, ConnectionFailure):
        pass  # never break the app just because logging failed
