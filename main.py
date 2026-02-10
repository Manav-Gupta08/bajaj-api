import os
import math
from typing import Any, Dict, List

import cohere
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# -------------------------
# App & Env
# -------------------------

load_dotenv()
app = FastAPI()

OFFICIAL_EMAIL = os.getenv("OFFICIAL_EMAIL", "manav0730.be23@chitkara.edu.in")
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")

co = cohere.Client(COHERE_API_KEY) if COHERE_API_KEY else None

ALLOWED_KEYS = {"fibonacci", "prime", "lcm", "hcf", "AI"}

# -------------------------
# Helpers (Math)
# -------------------------

def build_fibonacci(n: int) -> List[int]:
    if n <= 0:
        return []
    if n == 1:
        return [0]

    seq = [0, 1]
    while len(seq) < n:
        seq.append(seq[-1] + seq[-2])
    return seq


def is_prime(num: int) -> bool:
    if num < 2:
        return False
    if num in (2, 3):
        return True
    if num % 2 == 0:
        return False

    limit = int(math.isqrt(num))
    for i in range(3, limit + 1, 2):
        if num % i == 0:
            return False
    return True


def extract_primes(nums: List[int]) -> List[int]:
    return [x for x in nums if is_prime(x)]


def lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // math.gcd(a, b)


def lcm_of_list(nums: List[int]) -> int:
    result = nums[0]
    for x in nums[1:]:
        result = lcm(result, x)
    return result


def hcf_of_list(nums: List[int]) -> int:
    result = abs(nums[0])
    for x in nums[1:]:
        result = math.gcd(result, abs(x))
    return result


# -------------------------
# Helpers (Response)
# -------------------------

def ok(data: Any) -> Dict[str, Any]:
    return {
        "is_success": True,
        "official_email": OFFICIAL_EMAIL,
        "data": data
    }


def fail(msg: str) -> Dict[str, Any]:
    return {
        "is_success": False,
        "official_email": OFFICIAL_EMAIL,
        "error": msg
    }


def bad_request(msg: str):
    return JSONResponse(status_code=400, content=fail(msg))


# -------------------------
# Helpers (AI - Cohere)
# -------------------------

async def ask_ai_one_word(question: str) -> str:
    if not co:
        return "Unknown"

    try:
        prompt = (
            "Answer in exactly ONE WORD only.\n"
            "No punctuation. No explanation.\n\n"
            f"Question: {question}"
        )

        response = co.chat(
            model="command-r",
            message=prompt
        )

        text = (response.text or "").strip()
        if not text:
            return "Unknown"

        word = text.split()[0].strip(".,!?;:\"'()[]{}")
        return word if word else "Unknown"

    except Exception:
        return "Unknown"


# -------------------------
# API Endpoints
# -------------------------

@app.get("/health")
async def health():
    return {
        "is_success": True,
        "official_email": OFFICIAL_EMAIL
    }


@app.post("/bfhl")
async def bfhl(request: Request):
    try:
        body = await request.json()
    except Exception:
        return bad_request("Invalid JSON")

    if not isinstance(body, dict):
        return bad_request("Request body must be a JSON object")

    if len(body) != 1:
        return bad_request("Request must contain exactly one key")

    key = next(iter(body))
    if key not in ALLOWED_KEYS:
        return bad_request("Invalid key")

    value = body[key]

    if key == "fibonacci":
        if not isinstance(value, int):
            return bad_request("fibonacci must be an integer")
        if value < 0 or value > 5000:
            return bad_request("fibonacci out of range")
        return ok(build_fibonacci(value))

    if key == "prime":
        if not isinstance(value, list) or not all(isinstance(x, int) for x in value):
            return bad_request("prime must be integer array")
        return ok(extract_primes(value))

    if key == "lcm":
        if not isinstance(value, list) or not value:
            return bad_request("lcm must be non-empty integer array")
        return ok(lcm_of_list(value))

    if key == "hcf":
        if not isinstance(value, list) or not value:
            return bad_request("hcf must be non-empty integer array")
        return ok(hcf_of_list(value))

    if key == "AI":
        if not isinstance(value, str) or not value.strip():
            return bad_request("AI must be a question string")
        answer = await ask_ai_one_word(value.strip())
        return ok(answer)

    return JSONResponse(status_code=500, content=fail("Unexpected error"))
