"""Check BUY and SELL against fictional Bid/Ask quotes. No video or account needed."""
from pathlib import Path
from math import isclose
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import OverlayItem


def main():
    # time, bid, ask, expected BUY, expected SELL (USD)
    quotes = [
        (0.0, 3999.80, 4000.00, -1.00,  0.00),
        (0.5, 4000.00, 4000.20,  0.00, -1.00),
        (1.0, 4001.25, 4001.45,  6.25, -7.25),
    ]
    print("SIMULATION | XAUUSD | entry 4000.00 | 0.05 lot | 100 units/lot")
    for column, side in enumerate(("BUY", "SELL"), 3):
        order = OverlayItem(
            item_id=column, side=side, lot="0.05", amount="0", end_amount="0",
            currency="USD", y_norm=0.5, symbol="XAUUSD", contract_size="100",
            order_price_text="4000.00",
            price_keyframes=[dict(progress=t, bid=b, ask=a) for t, b, a, *_ in quotes],
        )
        for row in quotes:
            pnl = order.calculated_profit(row[0])
            expected = row[column]
            if pnl is None or not isclose(pnl, expected, abs_tol=1e-8):
                raise ValueError(f"{side}: got {pnl}, expected {expected}")
            print(f"{side:4} {row[0]:4.0%}  {pnl:+z.2f} USD")


if __name__ == "__main__":
    main()
