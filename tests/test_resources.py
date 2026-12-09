from lf4d_alignment import resources


def test_auto_workers_use_cpu_and_memory_budgets(monkeypatch):
    monkeypatch.setattr(resources, "effective_cpu_count", lambda: 20)
    monkeypatch.setattr(resources, "available_memory_bytes", lambda: 1000)
    allocation = resources.choose_worker_allocation(10, 150)
    assert allocation["cpu_budget"] == 16
    assert allocation["memory_budget_bytes"] == 750
    assert allocation["worker_count"] == 5
    assert allocation["threads_per_worker"] == 3


def test_explicit_workers_can_lower_but_not_exceed_safe_allocation(monkeypatch):
    monkeypatch.setattr(resources, "effective_cpu_count", lambda: 8)
    monkeypatch.setattr(resources, "available_memory_bytes", lambda: 10_000)
    allocation = resources.choose_worker_allocation(6, 100, requested_workers=4)
    assert allocation["worker_count"] == 4
    assert allocation["threads_per_worker"] == 1
