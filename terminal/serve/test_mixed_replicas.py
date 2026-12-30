import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from serve.modular_env import apply_serve_options
from serve.replicas import ReplicaEngine, configure_mixed, gpu_groups, replica_cfg
from serve.server import EngineDied, Vision, layer_split_of


class Child:
    gen = 0
    batch = 8
    max_context = 8192
    up = True
    last = {}

    def alive(self):
        return self.up

    def generate(self, ids, max_new, sampling, cancel):
        yield 42

    def close(self):
        self.up = False


@pytest.fixture
def pool():
    engine = ReplicaEngine([Child(), Child()], mixed_groups=[[0, 1], [2]])
    engine.heal = Mock()
    return engine


@pytest.mark.parametrize("gpu,n,groups", [("2,0,1", 2, [[2, 0], [1]]),
                                          ("0,1,2,3", 2, [[0, 1], [2, 3]]),
                                          ("0,1,2,3", 4, [[0], [1], [2], [3]])])
def test_groups(gpu, n, groups):
    cfg = dict(gpu=gpu, replicas=n, args=["--native", "q.gguf"])
    configure_mixed(cfg)
    assert gpu_groups(cfg) == groups
    for i, g in enumerate(groups):
        child = replica_cfg(cfg, i, g)
        assert "--tp" not in child["args"]
        assert ("--mixed-replica-pair" in child["args"]) == (len(g) == 2)
        assert not layer_split_of(child)


def test_server_uses_one_replica_pool(monkeypatch):
    from serve import server

    def spawn(exe, args, **kwargs):
        child = Child()
        child.cards = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
        child.args = args
        return child

    monkeypatch.setattr(server, "StrataEngine", spawn)
    cfg = dict(gpu=[0, 1, 2], arch="qwen4exp_q4_lite", backend="cuda",
               args=["--native", "q.gguf"], drafting="off", replica_cpus=False, replica_shared_arena=False)
    apply_serve_options(cfg, SimpleNamespace(split="mixed", replicas=2, kv_archive_gb=2))
    pool = server.start_replicas(cfg, gpu_groups(cfg), "tundra", [], False, offline=True)
    try:
        assert type(pool) is ReplicaEngine
        assert pool.mixed_widths == [2, 1]
        assert [e.cards for e in pool.engines] == ["0,1", "2"]
        for i, child in enumerate(pool.engines):
            assert ("--mixed-replica-pair" in child.args) == (i == 0)
            assert "--tp" not in child.args and "--layer-split" not in child.args
            assert child.args[child.args.index("--kv-archive-gb") + 1] == "2"
    finally:
        pool.close()


@pytest.mark.parametrize("gpu", ["0,0,1", "0", "0,1,2,3,4", "-1,1,2"])
def test_bad_groups(gpu):
    with pytest.raises(ValueError):
        configure_mixed(dict(gpu=gpu, args=["--native", "q.gguf"]))


@pytest.mark.parametrize("flag", ["--tp", "--ep", "--layer-split", "--peer-device", "--expert-cache-device2",
                                  "--mixed-replica-pair"])
def test_mixed_refuses_nested_sharding(flag):
    with pytest.raises(ValueError, match="chooses its own GPU groups"):
        configure_mixed(dict(gpu=[0, 1, 2], args=["--native", "q.gguf", flag, "2"]))


def test_first_and_full(pool):
    assert pool.route([2] * 4096) == 0
    pool.inflight[0] = 8
    assert pool.route([3] * 4096) == 1
    pool.engines[1].max_context = 1024
    assert pool.route([4] * 4096) == 0


def test_affinity_and_generation(pool):
    ids = list(range(2048))
    pool.router.note(1, ids)
    assert pool.route(ids + [3]) == 1
    pool.engines[1].gen += 1
    assert pool.route(ids + [4]) == 0


def test_ttft_tie_and_measured_rates(pool):
    pool.prefill_ewma = [5000, 5000]
    pool.decode_ewma = [80, 80]
    assert pool.route([2] * 128) == 0
    assert pool.route([3] * 128) == 1
    pool.prefill_ewma = [300, 5000]
    assert pool.route([2] * 2048) == 1


def test_failover(pool):
    pool.engines[0].up = False
    assert pool.route([1] * 64) == 1
    pool.heal.assert_called_once()
    pool.engines[1].up = False
    assert pool.route([]) == -1


def test_close_drains_open_streams(pool):
    stream = pool.generate([1], 2, {}, threading.Event())
    assert next(stream) == 42
    thread = threading.Thread(target=pool.close)
    thread.start()
    with pool.drained:
        assert pool.drained.wait_for(lambda: pool.closing, timeout=1)
    assert all(e.up for e in pool.engines)
    with pytest.raises(EngineDied):
        next(pool.generate([2], 1, {}, threading.Event()))
    stream.close()
    thread.join(2)
    assert not thread.is_alive()
    assert not any(e.up for e in pool.engines)
    assert pool.inflight == [0, 0]


def test_reader_mode():
    cfg = dict(exe="tundra-vision", model="model", mmproj="proj", gpu=True, mode="on-demand")
    args = Vision.reader_args(cfg)
    assert args[args.index("--vision-mode") + 1] == "on-demand"
    assert "--vision-mode" not in Vision.reader_args({**cfg, "gpu": False})


def test_archive_and_reader_validation():
    cfg = dict(args=["--native", "q.gguf"])
    with pytest.raises(ValueError):
        apply_serve_options(cfg, SimpleNamespace(kv_archive_gb=-1))
    with pytest.raises(ValueError):
        apply_serve_options(cfg, SimpleNamespace(vision_mode="on-demand"))
    cfg["vision"] = dict(mmproj="v.gguf", gpu=False)
    apply_serve_options(cfg, SimpleNamespace(kv_archive_gb=3, vision_mode="on-demand"))
    assert cfg["args"][-2:] == ["--kv-archive-gb", "3"]
    assert cfg["vision"] == dict(mmproj="v.gguf", gpu=True, elastic=False, mode="on-demand")


def test_mixed_groups_match_children():
    with pytest.raises(ValueError):
        ReplicaEngine([Child(), Child()], mixed_groups=[[0, 1]])
    with pytest.raises(ValueError):
        ReplicaEngine([Child(), Child()], mixed_groups=[[0, 1], []])
