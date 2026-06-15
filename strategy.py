import logging
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Any

from almanak.framework.intents import Intent
from almanak.framework.market import MarketSnapshot
from almanak.framework.market.errors import (
    BalanceUnavailableError,
    MarketSnapshotError,
    PoolReservesUnavailableError,
    PriceUnavailableError,
    RSIUnavailableError,
    SlippageEstimateUnavailableError,
)
from almanak.framework.strategies import IntentStrategy, almanak_strategy

logger = logging.getLogger(__name__)


def _safe(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, Decimal):
        return str(v)
    if isinstance(v, datetime | date):
        return v.isoformat()
    if isinstance(v, Enum):
        return getattr(v, "value", str(v))
    return v


@almanak_strategy(
    name="gold_t_a_p_a_x_g",
    description="4h RSI crossover swap strategy for PAXG/USDC on Uniswap V3",
    version="1.0.0",
    author="Generated",
    tags=["ta", "rsi", "swap", "uniswap_v3"],
    supported_chains=["ethereum"],
    supported_protocols=["uniswap_v3"],
    intent_types=["SWAP", "HOLD"],
    default_chain="ethereum",
    quote_asset="USD",
)
class GoldTAPAXGStrategy(IntentStrategy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.protocol = str(self.get_config("protocol", "uniswap_v3"))
        self.base_token = str(self.get_config("base_token", "PAXG"))
        self.quote_token = str(self.get_config("quote_token", "USDC"))
        self.data_granularity = str(self.get_config("data_granularity", "4h"))
        self.rsi_period = int(self.get_config("rsi_period", 14))
        self.buy_arm_below = Decimal(str(self.get_config("buy_arm_below", "35")))
        self.buy_cross_above = Decimal(str(self.get_config("buy_cross_above", "35")))
        self.sell_arm_above = Decimal(str(self.get_config("sell_arm_above", "65")))
        self.sell_cross_below = Decimal(str(self.get_config("sell_cross_below", "65")))
        self.buy_quote_fraction = Decimal(str(self.get_config("buy_quote_fraction", "0.95")))
        self.idle_quote_fraction = Decimal(str(self.get_config("idle_quote_fraction", "0.05")))
        self.min_profit_multiple = Decimal(str(self.get_config("min_profit_multiple", "1.008")))
        self.max_slippage_bps = int(self.get_config("max_slippage_bps", 50))
        self.max_price_impact_pct = Decimal(str(self.get_config("max_price_impact_pct", "0.005")))
        self.fee_tier_bps = int(self.get_config("fee_tier_bps", 3000))
        self.min_trade_usdc = Decimal(str(self.get_config("min_trade_usdc", "25")))
        self.min_paxg_balance = Decimal(str(self.get_config("min_paxg_balance", "0.001")))
        self.pool_address = str(self.get_config("pool_address", "")).lower()
        self.force_action = str(self.get_config("force_action", "") or "").lower()

        self._last_processed_4h_bucket_start: datetime | None = None
        self._previous_rsi: Decimal | None = None
        self._buy_armed = False
        self._sell_armed = False
        self._entry_usdc_spent: Decimal | None = None
        self._entry_paxg_received: Decimal | None = None
        self._entry_price: Decimal | None = None
        self._entry_timestamp: datetime | None = None
        self._pending_entry_usdc_spent: Decimal | None = None
        self._pending_entry_price: Decimal | None = None
        self._pending_entry_timestamp: datetime | None = None
        self._last_signal = "neutral"

    def decide(self, market: MarketSnapshot) -> Intent:
        if self.force_action:
            return self._forced_intent(market)

        timestamp = market.timestamp
        bucket_start = self._bucket_start(timestamp)
        if self._last_processed_4h_bucket_start == bucket_start:
            return Intent.hold(reason="Waiting for next confirmed 4h close")

        try:
            rsi = market.rsi(self.base_token, period=self.rsi_period, timeframe=self.data_granularity)
            quote_balance = market.balance(self.quote_token)
            base_balance = market.balance(self.base_token)
            base_price = market.price(self.base_token)
        except (RSIUnavailableError, BalanceUnavailableError, PriceUnavailableError, MarketSnapshotError, ValueError) as exc:
            self._mark_candle_processed(bucket_start=bucket_start, current_rsi=None)
            return Intent.hold(reason=f"Required market data unavailable: {exc}")

        current_rsi = Decimal(str(rsi.value))
        has_paxg_position = base_balance.balance >= self.min_paxg_balance

        if has_paxg_position:
            self._buy_armed = False
            if current_rsi > self.sell_arm_above:
                self._sell_armed = True
            intent = self._decide_sell(
                market=market,
                base_balance=base_balance.balance,
                base_price=base_price,
                current_rsi=current_rsi,
            )
        else:
            self._sell_armed = False
            if current_rsi < self.buy_arm_below:
                self._buy_armed = True
            intent = self._decide_buy(
                market=market,
                quote_balance=quote_balance.balance,
                current_rsi=current_rsi,
                current_timestamp=timestamp,
                base_price=base_price,
            )

        self._mark_candle_processed(bucket_start=bucket_start, current_rsi=current_rsi)
        return intent

    def _decide_buy(
        self,
        market: MarketSnapshot,
        quote_balance: Decimal,
        current_rsi: Decimal,
        current_timestamp: datetime,
        base_price: Decimal,
    ) -> Intent:
        if not self._buy_armed:
            return Intent.hold(reason="Buy not armed; waiting for RSI below threshold")

        if self._previous_rsi is None or not (
            self._previous_rsi < self.buy_arm_below and current_rsi >= self.buy_cross_above
        ):
            return Intent.hold(reason="Buy armed; waiting for RSI cross above threshold")

        quote_to_keep = quote_balance * self.idle_quote_fraction
        quote_to_spend = min(quote_balance * self.buy_quote_fraction, quote_balance - quote_to_keep)
        if quote_to_spend < self.min_trade_usdc:
            return Intent.hold(reason="Insufficient USDC for minimum trade size")

        if self.pool_address:
            try:
                reserves = market.pool_reserves(self.pool_address, chain=self.chain)
            except (PoolReservesUnavailableError, MarketSnapshotError, ValueError) as exc:
                return Intent.hold(reason=f"Pool liquidity unavailable: {exc}")
            if int(getattr(reserves, "liquidity", 0) or 0) <= 0:
                return Intent.hold(reason="Pool liquidity is insufficient")

        slippage_check = self._check_slippage(
            market=market,
            token_in=self.quote_token,
            token_out=self.base_token,
            amount=quote_to_spend,
        )
        if slippage_check is not None:
            return Intent.hold(reason=slippage_check)

        self._pending_entry_usdc_spent = quote_to_spend
        self._pending_entry_price = Decimal(str(base_price)) if base_price > 0 else None
        self._pending_entry_timestamp = current_timestamp

        return Intent.swap(
            from_token=self.quote_token,
            to_token=self.base_token,
            amount=quote_to_spend,
            max_slippage=Decimal(self.max_slippage_bps) / Decimal("10000"),
            max_price_impact=self.max_price_impact_pct,
            protocol=self.protocol,
            chain=self.chain,
        )

    def _decide_sell(self, market: MarketSnapshot, base_balance: Decimal, base_price: Decimal, current_rsi: Decimal) -> Intent:
        if not self._sell_armed:
            return Intent.hold(reason="Sell not armed; waiting for RSI above threshold")

        if self._previous_rsi is None or not (
            self._previous_rsi > self.sell_arm_above and current_rsi <= self.sell_cross_below
        ):
            return Intent.hold(reason="Sell armed; waiting for RSI cross below threshold")

        if self._entry_usdc_spent is None:
            return Intent.hold(reason="Missing entry tracking; cannot evaluate profit gate")

        try:
            estimate = market.estimate_slippage(
                token_in=self.base_token,
                token_out=self.quote_token,
                amount=base_balance,
                chain=self.chain,
                protocol=self.protocol,
            )
        except (SlippageEstimateUnavailableError, MarketSnapshotError, ValueError) as exc:
            return Intent.hold(reason=f"Slippage/liquidity estimate unavailable: {exc}")

        effective_slippage_bps = Decimal(str(getattr(estimate, "effective_slippage_bps", 0)))
        price_impact_bps = Decimal(str(getattr(estimate, "price_impact_bps", 0)))
        recommended_max_size = Decimal(str(getattr(estimate, "recommended_max_size", 0)))

        if recommended_max_size > 0 and base_balance > recommended_max_size:
            return Intent.hold(reason="Insufficient pool liquidity for full-position sell")
        if effective_slippage_bps > Decimal(self.max_slippage_bps):
            return Intent.hold(reason="Estimated sell slippage exceeds configured tolerance")
        if price_impact_bps > self.max_price_impact_pct * Decimal("10000"):
            return Intent.hold(reason="Estimated sell price impact exceeds configured tolerance")

        pool_fee_pct = Decimal(self.fee_tier_bps) / Decimal("1000000")
        slippage_pct = effective_slippage_bps / Decimal("10000")
        estimated_usdc_out = base_balance * Decimal(str(base_price)) * (Decimal("1") - pool_fee_pct) * (Decimal("1") - slippage_pct)

        target = self._entry_usdc_spent * self.min_profit_multiple
        if estimated_usdc_out < target:
            return Intent.hold(reason="Profit gate not met for sell")

        return Intent.swap(
            from_token=self.base_token,
            to_token=self.quote_token,
            amount="all",
            max_slippage=Decimal(self.max_slippage_bps) / Decimal("10000"),
            max_price_impact=self.max_price_impact_pct,
            protocol=self.protocol,
            chain=self.chain,
        )

    def _check_slippage(self, market: MarketSnapshot, token_in: str, token_out: str, amount: Decimal) -> str | None:
        try:
            estimate = market.estimate_slippage(
                token_in=token_in,
                token_out=token_out,
                amount=amount,
                chain=self.chain,
                protocol=self.protocol,
            )
        except (SlippageEstimateUnavailableError, MarketSnapshotError, ValueError) as exc:
            return f"Slippage/liquidity estimate unavailable: {exc}"

        effective_slippage_bps = Decimal(str(getattr(estimate, "effective_slippage_bps", 0)))
        price_impact_bps = Decimal(str(getattr(estimate, "price_impact_bps", 0)))
        recommended_max_size = Decimal(str(getattr(estimate, "recommended_max_size", 0)))

        if recommended_max_size > 0 and amount > recommended_max_size:
            return "Insufficient pool liquidity for intended trade size"
        if effective_slippage_bps > Decimal(self.max_slippage_bps):
            return "Estimated slippage exceeds configured tolerance"
        if price_impact_bps > self.max_price_impact_pct * Decimal("10000"):
            return "Estimated price impact exceeds configured tolerance"
        return None

    def _forced_intent(self, market: MarketSnapshot) -> Intent:
        if self.force_action == "buy":
            try:
                quote_balance = market.balance(self.quote_token)
            except (BalanceUnavailableError, MarketSnapshotError, ValueError) as exc:
                return Intent.hold(reason=f"Force buy skipped: quote balance unavailable ({exc})")

            quote_to_keep = quote_balance.balance * self.idle_quote_fraction
            amount = min(quote_balance.balance * self.buy_quote_fraction, quote_balance.balance - quote_to_keep)
            if amount < self.min_trade_usdc:
                return Intent.hold(reason="Force buy skipped: insufficient USDC balance")

            return Intent.swap(
                from_token=self.quote_token,
                to_token=self.base_token,
                amount=amount,
                max_slippage=Decimal(self.max_slippage_bps) / Decimal("10000"),
                max_price_impact=self.max_price_impact_pct,
                protocol=self.protocol,
                chain=self.chain,
            )
        if self.force_action == "sell":
            return Intent.swap(
                from_token=self.base_token,
                to_token=self.quote_token,
                amount="all",
                max_slippage=Decimal(self.max_slippage_bps) / Decimal("10000"),
                max_price_impact=self.max_price_impact_pct,
                protocol=self.protocol,
                chain=self.chain,
            )
        raise ValueError(f"Unknown force_action: {self.force_action!r}")

    def _bucket_start(self, timestamp: datetime) -> datetime:
        ts_utc = timestamp.astimezone(UTC)
        return ts_utc.replace(hour=(ts_utc.hour // 4) * 4, minute=0, second=0, microsecond=0)

    def _mark_candle_processed(self, bucket_start: datetime, current_rsi: Decimal | None) -> None:
        self._last_processed_4h_bucket_start = bucket_start
        if current_rsi is not None:
            self._previous_rsi = current_rsi

    def on_intent_executed(self, intent, success: bool, result):
        if not success or getattr(intent.intent_type, "value", "") != "SWAP":
            return

        from_token = getattr(intent, "from_token", "")
        to_token = getattr(intent, "to_token", "")

        if from_token == self.quote_token and to_token == self.base_token:
            spent = self._pending_entry_usdc_spent
            price = self._pending_entry_price
            timestamp = self._pending_entry_timestamp
            received = None
            swap_amounts = getattr(result, "swap_amounts", None)
            if swap_amounts is not None:
                amount_out = getattr(swap_amounts, "amount_out_decimal", None)
                if amount_out is not None:
                    received = Decimal(str(amount_out))
            if received is None and spent is not None and price is not None and price > 0:
                received = spent / price

            self._entry_usdc_spent = spent
            self._entry_paxg_received = received
            self._entry_price = price
            self._entry_timestamp = timestamp
            self._buy_armed = False
            self._last_signal = "buy"

        elif from_token == self.base_token and to_token == self.quote_token:
            self._entry_usdc_spent = None
            self._entry_paxg_received = None
            self._entry_price = None
            self._entry_timestamp = None
            self._sell_armed = False
            self._last_signal = "sell"

    def get_persistent_state(self):
        return {
            "last_processed_4h_bucket_start": self._last_processed_4h_bucket_start.isoformat()
            if self._last_processed_4h_bucket_start
            else None,
            "previous_rsi": str(self._previous_rsi) if self._previous_rsi is not None else None,
            "buy_armed": self._buy_armed,
            "sell_armed": self._sell_armed,
            "entry_usdc_spent": str(self._entry_usdc_spent) if self._entry_usdc_spent is not None else None,
            "entry_paxg_received": str(self._entry_paxg_received) if self._entry_paxg_received is not None else None,
            "entry_price": str(self._entry_price) if self._entry_price is not None else None,
            "entry_timestamp": self._entry_timestamp.isoformat() if self._entry_timestamp else None,
            "last_signal": self._last_signal,
        }

    def load_persistent_state(self, state):
        if not state:
            return
        raw_bucket = state.get("last_processed_4h_bucket_start")
        self._last_processed_4h_bucket_start = datetime.fromisoformat(raw_bucket) if raw_bucket else None

        raw_prev_rsi = state.get("previous_rsi")
        self._previous_rsi = Decimal(str(raw_prev_rsi)) if raw_prev_rsi is not None else None

        self._buy_armed = bool(state.get("buy_armed", False))
        self._sell_armed = bool(state.get("sell_armed", False))

        raw_entry_usdc = state.get("entry_usdc_spent")
        self._entry_usdc_spent = Decimal(str(raw_entry_usdc)) if raw_entry_usdc is not None else None

        raw_entry_paxg = state.get("entry_paxg_received")
        self._entry_paxg_received = Decimal(str(raw_entry_paxg)) if raw_entry_paxg is not None else None

        raw_entry_price = state.get("entry_price")
        self._entry_price = Decimal(str(raw_entry_price)) if raw_entry_price is not None else None

        raw_entry_ts = state.get("entry_timestamp")
        self._entry_timestamp = datetime.fromisoformat(raw_entry_ts) if raw_entry_ts else None
        self._last_signal = str(state.get("last_signal", "neutral"))

    def get_status(self) -> dict[str, Any]:
        return {
            "strategy": "gold_t_a_p_a_x_g",
            "chain": self.chain,
            "pair": f"{self.base_token}/{self.quote_token}",
            "data_granularity": self.data_granularity,
            "buy_armed": self._buy_armed,
            "sell_armed": self._sell_armed,
            "entry_usdc_spent": _safe(self._entry_usdc_spent),
            "entry_paxg_received": _safe(self._entry_paxg_received),
            "entry_price": _safe(self._entry_price),
            "entry_timestamp": _safe(self._entry_timestamp),
            "last_signal": self._last_signal,
        }

    def get_open_positions(self):
        from almanak.framework.teardown import PositionInfo, PositionType, TeardownPositionSummary

        positions = []
        try:
            market = self.create_market_snapshot()
            base_balance = market.balance(self.base_token)
            if base_balance.balance >= self.min_paxg_balance:
                positions.append(
                    PositionInfo(
                        position_type=PositionType.TOKEN,
                        position_id="gold_t_a_p_a_x_g_paxg",
                        chain=self.chain,
                        protocol=self.protocol,
                        value_usd=base_balance.balance_usd,
                        details={"asset": self.base_token, "quote": self.quote_token},
                    )
                )
        except (BalanceUnavailableError, MarketSnapshotError, ValueError):
            pass

        return TeardownPositionSummary(
            deployment_id=getattr(self, "deployment_id", "gold_t_a_p_a_x_g"),
            timestamp=datetime.now(UTC),
            positions=positions,
        )

    def generate_teardown_intents(self, mode=None, market=None) -> list[Intent]:
        from almanak.framework.teardown import TeardownMode

        if market is None:
            try:
                market = self.create_market_snapshot()
            except (MarketSnapshotError, ValueError):
                return []

        try:
            base_balance = market.balance(self.base_token)
        except (BalanceUnavailableError, MarketSnapshotError, ValueError):
            return []

        if base_balance.balance < self.min_paxg_balance:
            return []

        max_slippage = Decimal("0.03") if mode == TeardownMode.HARD else Decimal(self.max_slippage_bps) / Decimal("10000")
        return [
            Intent.swap(
                from_token=self.base_token,
                to_token=self.quote_token,
                amount="all",
                max_slippage=max_slippage,
                protocol=self.protocol,
                chain=self.chain,
            )
        ]
