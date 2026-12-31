"""CCASS 抓取重试回归：瞬态网络错误不打断归档。"""
import sys
from unittest.mock import patch

import pytest
import requests

ROOT = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
sys.path.insert(0, ROOT)
import scripts.fetch_ccass as fc  # noqa: E402


def test_with_retry_succeeds_after_transient():
    calls = {'n': 0}

    def flaky():
        calls['n'] += 1
        if calls['n'] < 3:
            raise requests.exceptions.ConnectionError('transient')
        return 'OK'

    with patch.object(fc.time, 'sleep', return_value=None):
        assert fc._with_retry(flaky, 'test') == 'OK'
    assert calls['n'] == fc.RETRY


def test_with_retry_raises_after_all_fail():
    def always():
        raise requests.exceptions.Timeout('down')

    with patch.object(fc.time, 'sleep', return_value=None):
        with pytest.raises(requests.exceptions.Timeout):
            fc._with_retry(always, 'test')


def test_fetch_one_retries_http_5xx():
    calls = {'n': 0}

    class Resp:
        def raise_for_status(self):
            if calls['n'] < 2:
                raise requests.exceptions.HTTPError('503')
        text = '<html></html>'

    def fake_post(self, url, data, timeout):
        calls['n'] += 1
        return Resp()

    sess = type('S', (), {'_form': {}, 'post': fake_post})()

    with patch.object(fc.time, 'sleep', return_value=None):
        assert fc.fetch_one(sess, '2026/12/30', '00700') is not None
    assert calls['n'] == 2
