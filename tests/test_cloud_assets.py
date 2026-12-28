"""Verify private release response handling without using credentials or the network."""
import pytest

from webgis import cloud_assets


class Response:
    def __init__(self, status, location=None):
        self.status_code = status
        self.headers = {"Location": location} if location else {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def install_session(monkeypatch, responses):
    calls = []

    class Session:
        trust_env = True

        def __init__(self):
            self.cookies = {}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get(self, url, **kwargs):
            assert not self.trust_env
            calls.append((url, kwargs))
            return responses.pop(0)

    monkeypatch.setattr(cloud_assets.requests, "Session", Session)
    return calls


def test_release_redirect_does_not_forward_token(monkeypatch):
    url = "https://release-assets.githubusercontent.com/test/object"
    calls = install_session(monkeypatch, [Response(302, url), Response(200)])
    with cloud_assets.github_binary("example/asset-repo", 101, "test-token") as response:
        assert response.status_code == 200
    assert calls[0][0] == "https://api.github.com/repos/example/asset-repo/releases/assets/101"
    assert calls[0][1]["headers"]["Authorization"] == "Bearer test-token"
    assert "headers" not in calls[1][1]
    assert all(not params["allow_redirects"] for _, params in calls)


def test_release_rejects_unrecognized_redirect(monkeypatch):
    calls = install_session(monkeypatch, [Response(302, "https://example.invalid/asset")])
    with pytest.raises(ValueError, match="asset download host"):
        with cloud_assets.github_binary("example/asset-repo", 101, "test-token"):
            pytest.fail("Unrecognized data host")
    assert len(calls) == 1


def test_release_direct_binary_response(monkeypatch):
    calls = install_session(monkeypatch, [Response(200)])
    with cloud_assets.github_binary("example/asset-repo", 101, "test-token") as response:
        assert response.status_code == 200
    assert len(calls) == 1
