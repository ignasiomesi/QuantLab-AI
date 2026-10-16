from strategies import MomentumStrategy, MovingAverageStrategy


def test_moving_average_does_not_read_execution_or_future_prices():
    observed = [100.0 + i for i in range(19)]
    strategy = MovingAverageStrategy({"short_window": 5, "long_window": 18})
    first = strategy.signal(observed + [1.0], 18, 19, 0, 1)
    second = strategy.signal(observed + [99999.0], 18, 19, 0, 1)
    assert first == second


def test_momentum_uses_only_prices_through_signal_index():
    observed = [100.0] * 10 + [103.0]
    strategy = MomentumStrategy({"window": 10, "buy_threshold_pct": 1.0})
    first = strategy.signal(observed + [1.0], 10, 11, 0, 1)
    second = strategy.signal(observed + [99999.0], 10, 11, 0, 1)
    assert first == second
    assert first.action == "BUY"


def test_strategy_parameters_are_validated():
    try:
        MovingAverageStrategy({"short_window": 18, "long_window": 5})
    except ValueError as exc:
        assert "short_window" in str(exc)
    else:
        raise AssertionError("Se aceptó una ventana corta mayor que la larga")
