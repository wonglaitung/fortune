"""逐股经验沉淀：解析/确定性 gate/事后对账回归。"""
import json
import os
import sys

from scripts.stock_experience import parse_report, _read_jsonl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SAMPLE = """# 综合分析报告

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
    assert by['0005.HK']['action'] == '观望'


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
