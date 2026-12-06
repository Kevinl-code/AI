import os
import sqlite3
import requests
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MONGO_URI = os.getenv("MONGO_URI")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"

app = FastAPI(title="AI Database Integration API")
def init_sqlite():
    conn = sqlite3.connect("chat_history.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prompt TEXT,
            response TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()
init_sqlite()

mongo_collection = None
if MONGO_URI:
    try:
        client = MongoClient(MONGO_URI)
        db = client["ai_logs_db"]
        mongo_collection = db["prompts"]
    except Exception as e:
        print(f"MongoDB connect aagala: {e}")


class PromptRequest(BaseModel):
    prompt: str

def ask_gemini(prompt: str) -> str:
    headers = {"Content-Type": "application/json", "x-goog-api-key": API_KEY}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    
    res = requests.post(GEMINI_URL, headers=headers, json=payload, timeout=15)
    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code, detail=res.text)
    return res.json()["candidates"][0]["content"]["parts"][0]["text"]

@app.post("/ask")
def ask_ai(req: PromptRequest):
    try:
        ai_reply = ask_gemini(req.prompt)
        timestamp = datetime.now().isoformat()
        conn = sqlite3.connect("chat_history.db")
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO logs (prompt, response, created_at) VALUES (?, ?, ?)",
            (req.prompt, ai_reply, timestamp)
        )
        conn.commit()
        conn.close()

        if mongo_collection is not None:
            mongo_collection.insert_one({
                "prompt": req.prompt,
                "response": ai_reply,
                "created_at": timestamp
            })
        return {"prompt": req.prompt, "response": ai_reply, "saved": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/history")
def get_history():
    """SQLite-la save aana ellaa prompts & replies-aiyum kaattum."""
    conn = sqlite3.connect("chat_history.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, prompt, response, created_at FROM logs ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return [
        {"id": r[0], "prompt": r[1], "response": r[2], "created_at": r[3]}
        for r in rows
    ]