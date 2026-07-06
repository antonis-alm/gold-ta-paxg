import importlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch


class _StreamlitStub(types.ModuleType):
    def __getattr__(self, _name):
        def _fn(*args, **kwargs):
            if args and callable(args[0]) and len(args) == 1 and not kwargs:
                return args[0]

            def _decorator(func):
                return func

            return _decorator

        return _fn


def _install_plotly_stubs() -> None:
    if "plotly" in sys.modules:
        return

    plotly_module = types.ModuleType("plotly")
    graph_objects_module = types.ModuleType("plotly.graph_objects")
    graph_objects_module.Figure = object
    graph_objects_module.Scatter = object
    graph_objects_module.Candlestick = object
    graph_objects_module.Bar = object

    subplots_module = types.ModuleType("plotly.subplots")

    def _make_subplots(*_args, **_kwargs):
        return object()

    subplots_module.make_subplots = _make_subplots

    sys.modules["plotly"] = plotly_module
    sys.modules["plotly.graph_objects"] = graph_objects_module
    sys.modules["plotly.subplots"] = subplots_module


def _load_dashboard_module():
    sys.modules.setdefault("streamlit", _StreamlitStub("streamlit"))
    _install_plotly_stubs()
    if "dashboard.ui" in sys.modules:
        return importlib.reload(sys.modules["dashboard.ui"])
    return importlib.import_module("dashboard.ui")


def test_dashboard_imports() -> None:
    module = _load_dashboard_module()
    assert callable(module.render_custom_dashboard)


def test_dashboard_builds_rsi_template_for_paxg_usdc_4h() -> None:
    module = _load_dashboard_module()
    strategy_config = {
        "rsi_period": 14,
        "buy_arm_below": 35,
        "sell_arm_above": 65,
        "data_granularity": "4h",
        "base_token": "PAXG",
        "quote_token": "USDC",
        "chain": "ethereum",
        "protocol": "uniswap_v3",
    }
    api_client = object()
    initial_session_state = {"existing": "state"}
    config = SimpleNamespace(base_token="ETH", quote_token="USDC", chain="base", protocol="aerodrome")
    prepared_session_state = {"prepared": True}

    with (
        patch("dashboard.ui.st.title") as mock_title,
        patch("dashboard.ui.get_rsi_config", return_value=config) as mock_get_rsi_config,
        patch("dashboard.ui.prepare_ta_session_state", return_value=prepared_session_state) as mock_prepare,
        patch("dashboard.ui.render_ta_dashboard") as mock_render,
    ):
        module.render_custom_dashboard("deploy-1", strategy_config, api_client, initial_session_state)

    mock_title.assert_called_once_with("Gold-TA-PAXG")
    mock_get_rsi_config.assert_called_once_with(
        period=14,
        overbought=65.0,
        oversold=35.0,
        timeframe="4h",
    )
    assert config.base_token == "PAXG"
    assert config.quote_token == "USDC"
    assert config.chain == "ethereum"
    assert config.protocol == "uniswap_v3"
    mock_prepare.assert_called_once_with(
        api_client,
        session_state=initial_session_state,
        config=config,
    )
    mock_render.assert_called_once_with("deploy-1", strategy_config, prepared_session_state, config)


def test_dashboard_defaults_to_4h_paxg_usdc_context() -> None:
    module = _load_dashboard_module()
    strategy_config = {"data_granularity": ""}
    config = SimpleNamespace(base_token="AAA", quote_token="BBB", chain="ccc", protocol="ddd")

    with (
        patch("dashboard.ui.st.title"),
        patch("dashboard.ui.get_rsi_config", return_value=config) as mock_get_rsi_config,
        patch("dashboard.ui.prepare_ta_session_state", return_value={}) as mock_prepare,
        patch("dashboard.ui.render_ta_dashboard"),
    ):
        module.render_custom_dashboard("deploy-2", strategy_config, object(), {})

    mock_get_rsi_config.assert_called_once_with(period=14, overbought=70.0, oversold=30.0, timeframe="4h")
    assert config.base_token == "PAXG"
    assert config.quote_token == "USDC"
    assert config.chain == "ethereum"
    assert config.protocol == "uniswap_v3"
    mock_prepare.assert_called_once()
