from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from almanak.framework.market import MarketSnapshotBuilder, RSIData, TokenBalance
from almanak.framework.teardown import TeardownMode

from strategy import GoldTAPAXGStrategy


@pytest.fixture
def base_config() -> dict:
    return {
        "chain": "ethereum",
        "protocol": "uniswap_v3",
        "pool_address": "0xb431c70f800100d87554ac1142c4a94c5fe4c0c4",
        "fee_tier_bps": 3000,
        "base_token": "PAXG",
        "quote_token": "USDC",
        "data_granularity": "4h",
        "rsi_period": 14,
        "buy_arm_below": 35,
        "buy_cross_above": 35,
        "sell_arm_above": 65,
        "sell_cross_below": 65,
        "buy_quote_fraction": "0.95",
        "idle_quote_fraction": "0.05",
        "min_profit_multiple": "1.008",
        "max_slippage_bps": 50,
        "max_price_impact_pct": "0.005",
        "min_trade_usdc": "25",
        "min_paxg_balance": "0.001",
        "force_action": "",
    }


@pytest.fixture
def strategy(base_config: dict) -> GoldTAPAXGStrategy:
    return GoldTAPAXGStrategy(
        config=base_config,
        chain="ethereum",
        wallet_address="0x" + "1" * 40,
    )


def make_market(
    *,
    ts: datetime,
    rsi: Decimal,
    usdc_balance: Decimal,
    paxg_balance: Decimal,
    paxg_price: Decimal = Decimal("2000"),
    slippage_bps: int = 10,
    impact_bps: int = 10,
    recommended_max_size: Decimal | None = None,
    liquidity: int = 1,
):
    market = MarketSnapshotBuilder.seeded(
        chain="ethereum",
        wallet_address="0x" + "2" * 40,
        timestamp=ts,
        prices={"PAXG": paxg_price, "USDC": Decimal("1")},
        balances={
            "USDC": TokenBalance(symbol="USDC", balance=usdc_balance, balance_usd=usdc_balance),
            "PAXG": TokenBalance(
                symbol="PAXG",
                balance=paxg_balance,
                balance_usd=paxg_balance * paxg_price,
            ),
        },
    )
    market.seed_rsi("PAXG", RSIData(value=rsi, period=14), timeframe="4h")

    def estimate_slippage(**kwargs):
        amount = Decimal(str(kwargs["amount"]))
        return SimpleNamespace(
            effective_slippage_bps=slippage_bps,
            price_impact_bps=impact_bps,
            recommended_max_size=recommended_max_size if recommended_max_size is not None else amount * Decimal("10"),
        )

    market.estimate_slippage = estimate_slippage
    market.pool_reserves = lambda *args, **kwargs: SimpleNamespace(liquidity=liquidity)
    return market


def test_waits_for_next_confirmed_4h_close(strategy: GoldTAPAXGStrategy):
    ts = datetime(2026, 1, 1, 0, 5, tzinfo=UTC)
    market = make_market(ts=ts, rsi=Decimal("34"), usdc_balance=Decimal("1000"), paxg_balance=Decimal("0"))
    strategy.decide(market)

    same_bucket_market = make_market(
        ts=ts + timedelta(minutes=30),
        rsi=Decimal("36"),
        usdc_balance=Decimal("1000"),
        paxg_balance=Decimal("0"),
    )
    result = strategy.decide(same_bucket_market)
    assert result.intent_type.value == "HOLD"
    assert "confirmed 4h close" in result.reason


def test_buy_cross_uses_95_percent_usdc(strategy: GoldTAPAXGStrategy):
    arm_market = make_market(
        ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        rsi=Decimal("34"),
        usdc_balance=Decimal("1000"),
        paxg_balance=Decimal("0"),
    )
    strategy.decide(arm_market)

    buy_market = make_market(
        ts=datetime(2026, 1, 1, 4, 5, tzinfo=UTC),
        rsi=Decimal("36"),
        usdc_balance=Decimal("1000"),
        paxg_balance=Decimal("0"),
    )
    intent = strategy.decide(buy_market)

    assert intent.intent_type.value == "SWAP"
    assert intent.from_token == "USDC"
    assert intent.to_token == "PAXG"
    assert intent.amount == Decimal("950")
    assert intent.max_slippage == Decimal("0.005")


def test_buy_blocked_on_insufficient_liquidity(strategy: GoldTAPAXGStrategy):
    strategy.decide(
        make_market(
            ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
            rsi=Decimal("34"),
            usdc_balance=Decimal("1000"),
            paxg_balance=Decimal("0"),
        )
    )

    result = strategy.decide(
        make_market(
            ts=datetime(2026, 1, 1, 4, 5, tzinfo=UTC),
            rsi=Decimal("36"),
            usdc_balance=Decimal("1000"),
            paxg_balance=Decimal("0"),
            recommended_max_size=Decimal("100"),
        )
    )

    assert result.intent_type.value == "HOLD"
    assert "liquidity" in result.reason.lower()


def test_sell_cross_holds_when_profit_gate_fails(strategy: GoldTAPAXGStrategy):
    strategy._entry_usdc_spent = Decimal("1000")

    strategy.decide(
        make_market(
            ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
            rsi=Decimal("68"),
            usdc_balance=Decimal("10"),
            paxg_balance=Decimal("0.5"),
            paxg_price=Decimal("1900"),
        )
    )

    result = strategy.decide(
        make_market(
            ts=datetime(2026, 1, 1, 4, 5, tzinfo=UTC),
            rsi=Decimal("64"),
            usdc_balance=Decimal("10"),
            paxg_balance=Decimal("0.5"),
            paxg_price=Decimal("1900"),
        )
    )

    assert result.intent_type.value == "HOLD"
    assert "profit gate" in result.reason.lower()


def test_sell_cross_swaps_all_when_profit_gate_passes(strategy: GoldTAPAXGStrategy):
    strategy._entry_usdc_spent = Decimal("1000")

    strategy.decide(
        make_market(
            ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
            rsi=Decimal("68"),
            usdc_balance=Decimal("10"),
            paxg_balance=Decimal("0.5"),
            paxg_price=Decimal("2200"),
        )
    )

    intent = strategy.decide(
        make_market(
            ts=datetime(2026, 1, 1, 4, 5, tzinfo=UTC),
            rsi=Decimal("64"),
            usdc_balance=Decimal("10"),
            paxg_balance=Decimal("0.5"),
            paxg_price=Decimal("2200"),
        )
    )

    assert intent.intent_type.value == "SWAP"
    assert intent.from_token == "PAXG"
    assert intent.to_token == "USDC"
    assert intent.amount == "all"


def test_force_action_buy_and_sell(base_config: dict):
    buy_strategy = GoldTAPAXGStrategy(
        config={**base_config, "force_action": "buy"},
        chain="ethereum",
        wallet_address="0x" + "1" * 40,
    )
    sell_strategy = GoldTAPAXGStrategy(
        config={**base_config, "force_action": "sell"},
        chain="ethereum",
        wallet_address="0x" + "1" * 40,
    )
    market = make_market(
        ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        rsi=Decimal("50"),
        usdc_balance=Decimal("1000"),
        paxg_balance=Decimal("1"),
    )

    buy_intent = buy_strategy.decide(market)
    sell_intent = sell_strategy.decide(market)

    assert buy_intent.intent_type.value == "SWAP"
    assert buy_intent.from_token == "USDC"
    assert sell_intent.intent_type.value == "SWAP"
    assert sell_intent.from_token == "PAXG"


def test_force_buy_holds_when_quote_balance_zero(base_config: dict):
    strategy = GoldTAPAXGStrategy(
        config={**base_config, "force_action": "buy"},
        chain="ethereum",
        wallet_address="0x" + "1" * 40,
    )
    market = make_market(
        ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        rsi=Decimal("50"),
        usdc_balance=Decimal("0"),
        paxg_balance=Decimal("0"),
    )

    intent = strategy.decide(market)
    assert intent.intent_type.value == "HOLD"
    assert "insufficient usdc" in intent.reason.lower()


def test_force_buy_holds_when_quote_balance_unavailable(base_config: dict):
    strategy = GoldTAPAXGStrategy(
        config={**base_config, "force_action": "buy"},
        chain="ethereum",
        wallet_address="0x" + "1" * 40,
    )
    market = make_market(
        ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        rsi=Decimal("50"),
        usdc_balance=Decimal("10"),
        paxg_balance=Decimal("0"),
    )

    def raise_balance_unavailable(_token: str):
        raise ValueError("quote balance missing")

    market.balance = raise_balance_unavailable
    intent = strategy.decide(market)
    assert intent.intent_type.value == "HOLD"
    assert "quote balance unavailable" in intent.reason.lower()


def test_on_intent_executed_records_entry(strategy: GoldTAPAXGStrategy):
    strategy._pending_entry_usdc_spent = Decimal("950")
    strategy._pending_entry_price = Decimal("2000")
    strategy._pending_entry_timestamp = datetime(2026, 1, 1, 4, 5, tzinfo=UTC)

    intent = SimpleNamespace(intent_type=SimpleNamespace(value="SWAP"), from_token="USDC", to_token="PAXG")
    result = SimpleNamespace(swap_amounts=SimpleNamespace(amount_out_decimal=Decimal("0.474")))
    strategy.on_intent_executed(intent, success=True, result=result)

    assert strategy._entry_usdc_spent == Decimal("950")
    assert strategy._entry_paxg_received == Decimal("0.474")
    assert strategy._entry_price == Decimal("2000")


def test_teardown_reports_and_closes_token_position(strategy: GoldTAPAXGStrategy):
    market = make_market(
        ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        rsi=Decimal("50"),
        usdc_balance=Decimal("10"),
        paxg_balance=Decimal("1"),
    )
    strategy.create_market_snapshot = lambda: market

    summary = strategy.get_open_positions()
    assert len(summary.positions) == 1

    soft_intents = strategy.generate_teardown_intents(mode=TeardownMode.SOFT, market=market)
    hard_intents = strategy.generate_teardown_intents(mode=TeardownMode.HARD, market=market)

    assert len(soft_intents) == 1
    assert soft_intents[0].from_token == "PAXG"
    assert hard_intents[0].max_slippage > soft_intents[0].max_slippage
