def test_config_resolves_relative_paths_and_environment_wins(tmp_path, monkeypatch):
    import os

    from xsaved.config import configuration

    config = tmp_path / "config.toml"
    config.write_text('database_url = "dbname=from_config"\ndata_dir = "data"\ngpu_idle_seconds = 30\n')
    monkeypatch.setenv("XSAVED_CONFIG", str(config))
    monkeypatch.setenv("XSAVED_DATABASE_URL", "dbname=override")
    monkeypatch.delenv("XSAVED_DATA_DIR", raising=False)
    monkeypatch.delenv("XSAVED_GPU_IDLE_SECONDS", raising=False)
    with configuration():
        assert os.environ["XSAVED_DATABASE_URL"] == "dbname=override"
        assert os.environ["XSAVED_DATA_DIR"] == str(tmp_path / "data")
        assert os.environ["XSAVED_GPU_IDLE_SECONDS"] == "30"
    assert "XSAVED_DATA_DIR" not in os.environ


def test_doctor_reports_database_extensions_and_queues(conn, tmp_path, monkeypatch, capsys):
    import subprocess

    from xsaved import cli, embed

    lock = tmp_path / "gpu.lock"
    lock.touch()
    monkeypatch.setenv("XSAVED_GPU_LOCK", str(lock))
    monkeypatch.setenv("XSAVED_CONFIG", "/dev/null")
    monkeypatch.setattr(embed, "inference_device", lambda: "cuda")
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: subprocess.CompletedProcess(args, 0))
    conn.execute("INSERT INTO likejs_fetches (tweet_id, ok) VALUES (1, false)")

    with embed.hold_gpu_lock(str(lock)):
        assert cli.main(["doctor"]) == 0
    report = capsys.readouterr().out
    for line in ("Postgres: reachable", "vector:", "pgroonga:", "Cookie: bookmark request succeeded",
                 "GPU device: cuda", "GPU lock: busy", "retry likes: 1", "images_without_ocr: 0"):
        assert line in report
