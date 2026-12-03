from alfred.ui import resources


def test_topic_detection_by_keyword():
    cfg = resources.load_config()
    assert resources.topics_for("What is the integral term in a PID controller?", cfg)[0] == "engineering"
    assert resources.topics_for("What is the capital of Chile and its geography?", cfg)[0] == "geography"


def test_no_topic_falls_back_to_general():
    cfg = resources.load_config()
    links = resources.links_for("zzz qqq", cfg)
    assert links and {l.topic for l in links} == {"general"}


def test_links_are_encoded_and_unique():
    links = resources.links_for("PID & motor control", resources.load_config())
    assert all("PID+%26+motor" in l.url or "PID%20%26%20motor" in l.url for l in links if "{q}" not in l.url)
    urls = [l.url for l in links]
    assert len(urls) == len(set(urls))
    assert all(u.startswith("https://") for u in urls)


def test_refuses_non_https_and_never_uses_shell():
    calls = []
    ok, msg = resources.open_in_browser("chrome", "file:///etc/passwd", launch=lambda *a, **k: calls.append(a))
    assert not ok and not calls


def test_missing_browser_is_reported(monkeypatch):
    monkeypatch.setattr(resources.shutil, "which", lambda exe: None)
    calls = []
    ok, msg = resources.open_in_browser("brave", "https://example.org", launch=lambda *a, **k: calls.append(a))
    assert not ok and "not installed" in msg and not calls


def test_opens_with_argv_list_not_shell(monkeypatch):
    monkeypatch.setattr(resources.shutil, "which", lambda exe: "/usr/bin/brave-browser" if exe == "brave-browser" else None)
    seen = {}
    def fake(argv, **kw):
        seen["argv"] = argv; seen["kw"] = kw
    ok, _ = resources.open_in_browser("brave", "https://example.org/?q=a%20b", launch=fake)
    assert ok and seen["argv"] == ["/usr/bin/brave-browser", "https://example.org/?q=a%20b"]
    assert "shell" not in seen["kw"]
