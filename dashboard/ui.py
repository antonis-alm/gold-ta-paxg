"""Gold-TA-PAXG dashboard using the TA template."""

from typing import Any

try:
    import streamlit as st
except ModuleNotFoundError:
    class _StreamlitFallback:
        @staticmethod
        def title(_text: str) -> None:
            return None

    st = _StreamlitFallback()

from almanak.framework.dashboard.templates import (
    get_rsi_config,
    prepare_ta_session_state,
    render_ta_dashboard,
)


def render_custom_dashboard(
    deployment_id: str,
    strategy_config: dict[str, Any],
    api_client: Any,
    session_state: dict[str, Any],
) -> None:
    st.title("Gold-TA-PAXG")

    config = get_rsi_config(
        period=int(strategy_config.get("rsi_period", 14)),
        overbought=float(strategy_config.get("sell_arm_above", 70)),
        oversold=float(strategy_config.get("buy_arm_below", 30)),
        timeframe=str(strategy_config.get("data_granularity") or "4h"),
    )
    config.base_token = str(strategy_config.get("base_token", "PAXG"))
    config.quote_token = str(strategy_config.get("quote_token", "USDC"))
    config.chain = str(strategy_config.get("chain", "ethereum"))
    config.protocol = str(strategy_config.get("protocol", "uniswap_v3"))

    session_state = prepare_ta_session_state(
        api_client,
        session_state=session_state,
        config=config,
    )

    render_ta_dashboard(deployment_id, strategy_config, session_state, config)
