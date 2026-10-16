import csv
import json
from datetime import date, timedelta
from pathlib import Path
import sys

import pytest
from historical import describe_dataset, load_prices, sha256_file
import main
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from import_stooq import parse_remote_csv
from import_ohlc import parse_eod_payload


def make_csv(path: Path, *, duplicate=False, bad_price=False, start=date(2025, 1, 1)):
    current = start
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['date', 'AAPL', 'MSFT', 'NVDA'])
        count = 0
        while count < 40:
            if current.weekday() < 5:
                writer.writerow([current.isoformat(), 200+count, -1 if bad_price and count == 6 else 300+count, 100+count])
                if duplicate and count == 7:
                    writer.writerow([current.isoformat(), 200+count, 300+count, 100+count])
                count += 1
            current += timedelta(days=1)


def test_loads_historical_csv(tmp_path):
    path = tmp_path / 'prices.csv'
    make_csv(path)
    rows = load_prices(path)
    assert len(rows) == 40
    assert rows[0]['prices']['AAPL'] == 200.0
    assert rows[-1]['date'] > rows[0]['date']


def test_describes_dataset_with_provenance_and_hash(tmp_path):
    path = tmp_path / 'prices.csv'
    make_csv(path)
    (tmp_path / 'source.json').write_text(json.dumps({
        'provider': 'test-provider',
        'source': 'fixture',
        'dataset_sha256': sha256_file(path),
        'price_basis': 'adjusted close',
    }), encoding='utf-8')
    metadata = describe_dataset(path)
    assert metadata['provider'] == 'test-provider'
    assert metadata['sha256'] == sha256_file(path)
    assert metadata['observations'] == 40
    assert metadata['stale'] is True


def test_marks_total_return_dataset_as_retrospective(tmp_path):
    path = tmp_path / 'prices.csv'
    make_csv(path)
    (tmp_path / 'source.json').write_text(json.dumps({
        'provider': 'OHLC.io',
        'adjustment': 'total_return',
        'price_basis': 'OHLC total_return close',
        'dataset_sha256': sha256_file(path),
    }), encoding='utf-8')

    metadata = describe_dataset(path)

    assert metadata['adjustment_lookahead'] is True
    assert metadata['point_in_time_safe'] is False
    assert metadata['point_in_time_warning']
    assert 'ajustados' in metadata['point_in_time_warning']


def test_rejects_metadata_hash_mismatch(tmp_path):
    path = tmp_path / 'prices.csv'
    make_csv(path)
    (tmp_path / 'source.json').write_text(json.dumps({'dataset_sha256': '0' * 64}), encoding='utf-8')
    with pytest.raises(ValueError, match='hash SHA-256'):
        describe_dataset(path)


def test_provider_challenge_is_not_treated_as_historical_csv():
    with pytest.raises(ValueError, match='verificación web'):
        parse_remote_csv('<html>This site requires JavaScript to verify your browser.</html>', 'AAPL')


def test_provider_csv_parser_accepts_valid_close_series():
    current = date(2023, 1, 2)
    rows = ['Date,Open,High,Low,Close,Volume']
    while len(rows) < 26:
        if current.weekday() < 5:
            rows.append(f'{current.isoformat()},10,11,9,{10 + len(rows) / 100},1000')
        current += timedelta(days=1)
    parsed = parse_remote_csv('\n'.join(rows), 'AAPL')
    assert len(parsed) == 25
    assert parsed['2023-01-02'] == pytest.approx(10.01)


def test_rejects_future_dates(tmp_path):
    path = tmp_path / 'future.csv'
    make_csv(path, start=date.today() + timedelta(days=1))
    with pytest.raises(ValueError, match='fechas futuras'):
        load_prices(path)


def test_ohlc_fixture_preserves_total_return_decimal_values():
    fixture_path = Path(__file__).parent / 'fixtures' / 'ohlc_eod_total_return.json'
    payload = json.loads(fixture_path.read_text(encoding='utf-8'))
    assert payload['fixture'] is True
    values, factors = parse_eod_payload(
        payload,
        'XNAS:AAPL',
        date(2023, 1, 1),
        date(2023, 1, 5),
    )
    assert values['2023-01-03'].as_tuple().exponent == -6
    assert str(values['2023-01-04']) == '102.000000'
    assert factors == {1}


def test_ohlc_parser_rejects_non_adjusted_fixture_response():
    payload = {
        'data': [{
            'date': '2023-01-03',
            'symbol': 'XNAS:AAPL',
            'open': '100', 'high': '101', 'low': '99', 'close': '100',
            'volume': '1', 'adjustment': 'raw', 'factor_set_version': 1,
        }]
    }
    with pytest.raises(ValueError, match='se requiere.*total_return'):
        parse_eod_payload(payload, 'XNAS:AAPL', date(2023, 1, 1), date(2023, 1, 5))


def test_rejects_invalid_or_missing_historical_data(tmp_path):
    path = tmp_path / 'prices.csv'
    with pytest.raises(ValueError, match='No existe'):
        load_prices(path)
    make_csv(path, duplicate=True)
    with pytest.raises(ValueError, match='duplicada'):
        load_prices(path)
    make_csv(path, bad_price=True)
    with pytest.raises(ValueError, match='positivos'):
        load_prices(path)


def test_executes_tomorrow_using_only_yesterday_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DB_PATH', tmp_path / 'signal-day.sqlite3')
    original = main.decision_for_symbol
    called_indices = []

    def observed(symbol, day_index, held):
        called_indices.append(day_index)
        return original(symbol, day_index, held)

    monkeypatch.setattr(main, 'decision_for_symbol', observed)
    client = TestClient(main.app)
    first = client.post('/api/step')
    assert first.status_code == 200
    # Se calcula una señal de mañana al pintar el mercado de hoy;
    # las primeras tres llamadas son las ejecutadas para avanzar el día.
    assert called_indices[:len(main.SYMBOLS)] == [main.START_INDEX] * len(main.SYMBOLS)
    assert 'Señal al cierre anterior' in first.json()['decisions'][0]['reason']
