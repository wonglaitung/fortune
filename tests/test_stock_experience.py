"""逐股经验沉淀：解析/确定性 gate/事后对账回归。"""
import json
import os
import sys

from scripts.stock_experience import parse_report, _read_jsonl, build_injection, _market_meta, build_injection as _inj

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SAMPLE = """> 🟢 正常市场：常规操作（上涨比例 70.3%）

# 综合分析报告

## 综合买卖建议

### 强烈买入信号（2-3只）

1. **2318.HK 中国平安**
   - 推荐理由：短期建议买入，中期建议买入，机器学习20天排序分数0.7036（池内偏强档），方向一致。
   - 操作建议：买入
   - 建议仓位：6%

### 持有/观望

1. **0005.HK 汇丰控股**
   - 推荐理由：短期建议观望，中期建议观察，等待趋势确认。

---
# 信息参考
"""


def test_parse_report(tmp_path):
    p = tmp_path / '2026-12-08.md'
    p.write_text(SAMPLE, encoding='utf-8')
    recs = parse_report(str(p), '2026-12-08')
    assert len(recs) == 2
    by = {r['code']: r for r in recs}
    assert by['2318.HK']['action'] == '买入'
    assert by['2318.HK']['position_pct'] == 6.0
    assert '排序分数0.7036' in by['2318.HK']['reason']
    assert by['2318.HK']['ml_score_20d'] == 0.7036
    assert by['2318.HK']['market_layer'] == 'normal'
    assert abs(by['2318.HK']['up_ratio'] - 0.703) < 1e-9
    assert by['0005.HK']['action'] == '观望'


def test_market_meta_bear():
    layer, up = _market_meta('> 🟠 熊市：收紧止损（上涨比例 23.9%）')
    assert layer == 'bear' and abs(up - 0.239) < 1e-9


def test_build_injection_has_caveat():
    path = os.path.join(ROOT, 'data', 'experience', 'ledger.jsonl')
    if not os.path.exists(path):
        return
    rows = _read_jsonl(path)
    code = rows[0]['code']
    txt = build_injection(code)
    assert code in txt
    assert '不作为买卖依据' in txt
    assert '依据：' in txt and '累计已兑现' in txt


def test_observation_when_consistent_tag():
    txt = build_injection('2318.HK')
    assert '描述性观察' in txt
    assert '非规律' in txt


def test_injection_budget_hard_cap():
    path = os.path.join(ROOT, 'data', 'experience', 'ledger.jsonl')
    if not os.path.exists(path):
        return
    code = _read_jsonl(path)[0]['code']
    for cap in (300, 600, 1200):
        txt = _inj(code, max_recent=50, max_chars=cap)
        assert len(txt) <= cap, (cap, len(txt))
        assert '不作为买卖依据' in txt and '不得据此自动改变判断或仓位' in txt


def test_watchlist_prompt_carries_experience():
    path = os.path.join(ROOT, 'data', 'experience', 'ledger.jsonl')
    if not os.path.exists(path):
        return
    import hsi_email as he
    code = _read_jsonl(path)[0]['code']
    name = _read_jsonl(path)[0]['name']
    sd = [{'stock_code': code, 'stock_name': name, 'current_price': 10.0, 'tech_info': '多头'}]
    prompt = he.HSIEmailSystem()._generate_analysis_prompt(
        investment_style='balanced', investment_horizon='short_term',
        data_type='watchlist', stock_data=sd, market_context='VIX 18', additional_info={})
    assert '历史判断与事后对账' in prompt
    assert '不得据此自动改变判断或仓位' in prompt
    assert prompt.count('口径：「事后判对/判错」') == 1, '口径应只在 prompt 顶部给一次'


def test_parse_ignores_other_sections(tmp_path):
    p = tmp_path / '2026-12-08.md'
    p.write_text(SAMPLE + '\n## 附录\n1. **9999.HK 幽灵**\n   - 推荐理由：不应被解析。\n', encoding='utf-8')
    recs = parse_report(str(p), '2026-12-08')
    assert all(r['code'] != '9999.HK' for r in recs)


def test_ledger_schema():
    path = os.path.join(ROOT, 'data', 'experience', 'ledger.jsonl')
    if not os.path.exists(path):
        return
    rows = _read_jsonl(path)
    assert rows
    for r in rows:
        assert set(('as_of', 'code', 'action', 'reason', 'gate', 'entry_price')) <= set(r)
        assert r['gate']['price_ok'] and r['entry_price'] > 0
