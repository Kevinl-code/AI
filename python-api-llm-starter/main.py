import os
import json
import time
import requests
from dotenv import load_dotenv


load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"


def call_gemini_api(prompt: str, max_retries: int = 3) -> dict | None:
    if not API_KEY:
        print("[Config Error] GEMINI_API_KEY is missing. Check your .env file.")
        return None
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": API_KEY,
    }
    payload = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "topic": {"type": "STRING"},
                    "summary": {"type": "STRING"},
                    "key_points": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"}
                    }
                },
                "required": ["topic", "summary", "key_points"]
            }
        }
    }

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                ENDPOINT,
                headers=headers,
                json=payload,
                timeout=15  
            )
            if response.status_code == 200:
                return parse_response(response.json())
            elif response.status_code == 400:
                print("[400 Bad Request] Invalid request format or prompt too long.")
                return None
            elif response.status_code == 401:
                print("[401 Unauthorized] Authentication failed. Check your API key.")
                return None
            elif response.status_code == 403:
                print("[403 Forbidden] API key is invalid or lacks permission for this model.")
                return None
            elif response.status_code == 429:
                wait_time = 2 ** attempt 
                print(f"[429 Rate Limit] Too many requests. Retrying in {wait_time}s (Attempt {attempt}/{max_retries})...")
                time.sleep(wait_time)
                continue
            elif response.status_code >= 500:
                wait_time = 2 ** attempt
                print(f"[{response.status_code} Server Error] Gemini server issue. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue
            else:
                print(f"[HTTP {response.status_code}] Unexpected error: {response.text}")
                return None
        except requests.exceptions.Timeout:
            print(f"[Timeout] Request took longer than 15s (Attempt {attempt}/{max_retries}).")
            if attempt < max_retries:
                time.sleep(2)
        except requests.exceptions.ConnectionError:
            print("[Connection Error] Could not connect. Check your internet connection.")
            return None
        except requests.exceptions.RequestException as e:
            print(f"[Network Error] An unexpected error occurred: {e}")
            return None
    print("[Failed] Max retries reached. Please try again later.")
    return None

def parse_response(raw_data: dict) -> dict | None:
    try:
        text_output = raw_data["candidates"][0]["content"]["parts"][0]["text"]
        structured_data = json.loads(text_output)
        return structured_data
    except (KeyError, IndexError):
        print("[Parse Error] Unexpected API response structure (possibly blocked by safety filters).")
        return None
    except json.JSONDecodeError:
        print("[JSON Error] The model did not return valid JSON.")
        return None


def main():
    print("=" * 50)
    print(f" Gemini API CLI Starter ({MODEL})")
    print(" Type 'exit' or 'quit' to stop.")
    print("=" * 50)

    while True:
        user_prompt = input("\nEnter your prompt: ").strip()
        if not user_prompt:
            print("Prompt cannot be empty. Try again.")
            continue
        if user_prompt.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        print("Thinking...")
        result = call_gemini_api(user_prompt)
        if result:
            print("\n--- Structured Response ---")
            print(f"Topic:   {result.get('topic')}")
            print(f"Summary: {result.get('summary')}")
            print("Key Points:")
            for idx, point in enumerate(result.get("key_points", []), start=1):
                print(f"  {idx}. {point}")
            print("---------------------------")

if __name__ == "__main__":
    main()