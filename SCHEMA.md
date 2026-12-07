Keys (ALL always present):
item      : string | null   (lowercase, no color in it)
quantity  : number | null   (number only)
unit      : "m"|"kg"|"pcs"|"roll"|null
color     : string | null   (lowercase)
intent    : "price_check"|"place_order"|"stock_check"

Rules:
- Not stated in message -> null. Never guess.
- 500m -> quantity 500, unit "m"
- Rate/price asked -> price_check
- Wants to buy/confirm -> place_order
- Asks availability -> stock_check
- Rate + order together -> place_order only if they confirm/ask to send, else price_check
- Two items in one message: excluded from this dataset