Keys (ALL always present):
item      : string | null   (lowercase, canonical name, no color in it)
quantity  : number | null   (number only)
unit      : "m"|"kg"|"pcs"|"roll"|null
color     : string | null   (lowercase, canonical name)
intent    : "price_check"|"place_order"|"stock_check"

Rules:
- Not stated in message -> null. Never guess.
- Quantity without a unit (e.g., "250 linen cream", "375 cotton blue") -> quantity as number (250, 375) and unit: null. Never infer or invent a unit like "pcs" or "roll".
- Attached quantity + unit (e.g., "500m") -> quantity: 500, unit: "m".
- Unit normalization: map variants and plurals to the canonical enum values ("mtr", "mtrs", "meter", "meters" -> "m"; "kgs", "kilo" -> "kg"; "pc", "piece", "pieces" -> "pcs"; "rolls" -> "roll").
- Item & color normalization: normalize Hinglish/shorthand spellings and abbreviations to canonical lowercase names (e.g., "blk", "blck" -> "black"; "yel" -> "yellow"; "wht" -> "white"; "pnk" -> "pink"; "cottn" -> "cotton").
- Quantity words & vague amounts: convert explicit number words/Hinglish numerals ("ek" -> 1, "do" -> 2, "sau" -> 100) to digits; vague/unquantified phrases ("thoda", "kuch", "sample") -> quantity: null, unit: null.
- Deadlines, urgency, and greetings ignored: delivery timelines ("kal tak", "by tomorrow", "urgent", "jaldi") and honorifics ("bhai", "sir", "boss") do not map to any schema field and are ignored.
- Intent rules:
  - Rate/price/quote asked ("rate", "bhav", "price", "kitne ka") -> "price_check"
  - Wants to buy/confirm/dispatch ("chahiye", "bhej do", "order", "dispatch", "pakka") -> "place_order"
  - Asks availability ("available", "stock mein", "hai kya") -> "stock_check"
  - Rate + order together -> "place_order" only if they explicitly confirm or ask to send, else "price_check".
- Two items in one message: excluded from this dataset.