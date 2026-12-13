from trial_ops_copilot.config import Settings


def test_defaults_load_without_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    s = Settings()
    assert s.llm_provider == "anthropic"
    assert s.mcp_actions_url.endswith("/mcp")


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    s = Settings()
    assert s.llm_provider == "openai"
    assert s.llm_model == "some-model"


def test_secrets_are_not_printed(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-123")
    s = Settings()
    assert "sk-test-123" not in repr(s)
