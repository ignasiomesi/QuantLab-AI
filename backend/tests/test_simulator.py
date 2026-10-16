import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main
from fastapi.testclient import TestClient


def test_paper_simulation_is_persistent_and_never_negative(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DB_PATH', tmp_path / 'test.sqlite3')
    client = TestClient(main.app)
    initial = client.get('/api/state')
    assert initial.status_code == 200
    assert initial.json()['mode'] == 'PAPER_ONLY'
    assert initial.json()['data_source'] == 'SYNTHETIC'
    assert initial.json()['equity'] == 15
    assert initial.json()['day'] == 0
    assert initial.json()['trades'] == []
    assert initial.json()['metrics']['available_cash'] == 15
    assert initial.json()['metrics']['realized_pnl'] == 0
    assert initial.json()['metrics']['unrealized_pnl'] == 0
    assert initial.json()['metrics']['max_drawdown_pct'] == 0
    assert initial.json()['metrics']['peak_equity'] == 15

    result = client.post('/api/run', json={'steps': 20})
    assert result.status_code == 200
    payload = result.json()
    assert payload['day'] == 20
    assert payload['processed_days'] == 20
    assert payload['cash'] >= 0
    assert payload['equity'] >= 0
    assert len(payload['history']) == 21
    assert len(payload['decisions']) > 0
    assert round(payload['metrics']['equity'], 4) == payload['equity']
    assert round(payload['metrics']['pnl'], 4) == payload['pnl']
    assert payload['metrics']['total_fees'] >= 0
    persisted = client.get('/api/state').json()
    assert persisted['day'] == 20
    assert persisted['equity'] == payload['equity']

    reopened = TestClient(main.app).get('/api/state').json()
    assert reopened['day'] == payload['day']
    assert reopened['metrics'] == payload['metrics']

    reset = client.post('/api/reset')
    assert reset.status_code == 200
    assert reset.json()['day'] == 0
    assert reset.json()['equity'] == 15
    assert reset.json()['metrics']['total_fees'] == 0


def test_cannot_overrun_or_do_negative_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DB_PATH', tmp_path / 'test2.sqlite3')
    client = TestClient(main.app)
    assert client.post('/api/run', json={'steps': -1}).status_code == 422
    for _ in range(7):
        client.post('/api/run', json={'steps': 20})
    last = client.get('/api/state').json()
    assert last['finished'] is True
    assert last['day'] == last['max_days']
    assert client.post('/api/step').status_code == 409


def test_deterministic_results_and_cash_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DB_PATH', tmp_path / 'repeat.sqlite3')
    client = TestClient(main.app)
    runs = []
    for trial in range(2):
        if trial:
            client.post('/api/reset')
        for _ in range(3):
            result = client.post('/api/run', json={'steps': 20}).json()
            assert result['cash'] >= 0
            assert result['equity'] > 0
            assert all(p['quantity'] >= 0 for p in result['positions'])
        runs.append(client.get('/api/state').json())
    assert runs[0]['equity'] == runs[1]['equity']
    assert runs[0]['trades'] == runs[1]['trades']
    assert len(runs[0]['trades']) > 0
