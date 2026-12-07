import json, re

SYSTEM = """You extract order details from noisy Hinglish WhatsApp messages sent to a textile distributor.
Return ONLY a JSON object with exactly these keys: item, quantity, unit, color, intent.
Rules:
- item: lowercase English fabric name, never include the color. null if not stated.
- quantity: a number only (e.g. 500). null if not stated.
- unit: one of "m", "kg", "pcs", "roll", or null if not stated. Never guess.
- color: lowercase English color. null if not stated.
- intent: "price_check" (asks rate), "place_order" (wants to buy/confirm/send), or "stock_check" (asks availability).
- Fix typos, convert quantity words to digits, translate Hindi to English. Anything not stated is null."""

def build_messages(msg):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}]

def parse_json(text):
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"\{.*?\}", t, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
        return None