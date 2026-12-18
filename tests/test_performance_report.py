"""性能报告生成测试：三周期免责 / 港股-only契约 / 小样本注 / 诚实摘要前置。

背景（2026-09-26）：性能报告曾给出三周期"分批建仓"类可执行建议，
其数据为重叠窗口生产历史（未 embargo），与严格验证结论镜像反转，
违反 DECISIONS D3 与 lessons 0.2 —— 本测试锁定修复后的报告契约。
2026-09-27 起报告只分析港股（A 股评估与市场分布节停用）。
"""
from datetime import datetime, timedelta

import pytest

from ml_services.performance_monitor import (
    assemble_report,
    generate_monthly_report,
)

# 合成历史的锚点（_multi_horizon_history 从 2026-07-01 起 90 天 ⇒ 止于 2026-09-28）。
# 所有走 `now` 默认值的 CI 调用必须显式传 ANS _MID，否则随真实日期推移，最短窗口
# 与合成数据失去重叠 ⇒ 测试变成"日期炸弹"（2026-10-15 实测：30 天窗口落到 14 天 → 掉格）。
_ANCHOR = datetime(2026, 9, 1)


def _recent(days):
    return (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')


def _pred(**kw):
    base = {
        'data_date': '2026-09-01',
        'stock_code': '0700.HK',
        'stock_name': '腾讯控股',
        'name': '腾讯控股',
        'sector': 'tech',
        'market': 'HK',
        'horizon': 20,
        'predicted_direction': 'up',
        'outcome': 'correct',
        'actual_return': 0.02,
    }
    base.update(kw)
    return base


def _three_horizon_history():
    """两条三周期齐全的记录（111 模式）+ 一条未到期记录。"""
    preds = []
    for d in [_recent(7), _recent(5)]:
        for h in (5, 10, 20):
            preds.append(_pred(data_date=d, horizon=h, predicted_direction='up'))
    preds.append(_pred(data_date=_recent(1), horizon=5, outcome=None))
    return {'predictions': preds}


def test_pattern_section_has_disclaimer_no_actions():
    """三周期节：有免责 + 无"建议"列 + 无具体操作词 + 列名降级。"""
    report = generate_monthly_report(_three_horizon_history())
    assert '不构成交易依据' in report
    assert '未做独立性去重' in report
    assert '表面准确率' in report
    assert '| 建议 |' not in report
    assert '分批建仓' not in report
    assert '谨慎减仓' not in report


def test_report_is_hk_only():
    """报告只分析港股：标题标港股、无市场分布节、混入的 A 股记录被剔除。"""
    mixed = {'predictions': [_pred(market='HK'), _pred(market='A', stock_code='600000', stock_name='浦发银行')]}
    report = generate_monthly_report(mixed)
    assert '# 预测性能报告（港股）' in report
    assert '市场分布' not in report
    assert 'A股' not in report
    assert '600000' not in report


def test_small_sample_note_present():
    """板块表下必须有小样本提示（n<30 无统计意义）。"""
    report = generate_monthly_report({'predictions': [_pred()]})
    assert '小样本提示' in report


def test_honest_summary_before_section_one():
    """D3：诚实摘要（lift/方向技能）必须前置到第一节之前，护栏段保留在末尾。"""
    report, extra_html = assemble_report(
        _three_horizon_history(), guardrail_line='## 判定：🟢 通过 → 可升级')
    idx_honest = report.find('## 诚实监控摘要')
    idx_s1 = report.find('## 一、')
    assert 0 <= idx_honest < idx_s1
    assert '方向技能' in report and '超额 lift' in report
    # 护栏段在末尾，且 html 片段包含两块
    assert report.find('## 策略护栏状态') > idx_s1
    assert '方向技能' in extra_html and '策略护栏状态' in extra_html


def _fake_guardrail_md(tmp_path, verdict="## 判定：🟢 通过 → 可升级", title="# 月度护栏复核（20d）"):
    p = tmp_path / "monthly_guardrail_test.md"
    p.write_text(
        f"{title}\n\n- 日期: 2026-09-25 04:56:58\n\n"
        "| 指标 | 值 | 门槛 |\n|------|----|------|\n"
        "| 净IR | **1.06** [-0.07,2.18] | ≥0.7 |\n"
        "| **PBO** | **0.47** | <0.5 |\n"
        "| **DSR**（最优 top5-neutral） | **0.981** | ≥0.95 |\n"
        f"\n{verdict}\n",
        encoding="utf-8")
    return str(p)


def test_guardrail_block_renders(monkeypatch, tmp_path):
    """20d 护栏块：三门槛/判定/日期齐全，🟢 带配比说明。"""
    from ml_services import performance_monitor as pm
    p = _fake_guardrail_md(tmp_path)
    monkeypatch.setattr(pm, "_guardrail_file_20d", lambda: p)
    b = pm._guardrail_block()
    assert '20d 辅助策略（TopK，raw 打分）护栏' in b
    assert '🟢 通过 → 可升级' in b and '15–20%' in b
    assert '1.06' in b and '0.47' in b and '0.981' in b
    assert '2026-09-25' in b and b.count('✅') == 3


def test_guardrail_block_new_format_with_excess_and_mde(monkeypatch, tmp_path):
    """新版报告：净IR 带括号标签 + 超额IR + MDE 必须解析出来，不能显示 '-'。"""
    from ml_services import performance_monitor as pm
    p = tmp_path / "new_guardrail.md"
    p.write_text(
        "# 月度护栏复核（20d）\n\n- 日期: 2026-11-26\n"
        "- 数据: `output/x_lgbm_20d/prediction_analysis.csv`\n\n"
        "| 指标 | 值 | 门槛 |\n|------|----|------|\n"
        "| 净IR（**绝对口径，含 beta**） | 0.18 [-0.98,1.37] | — 见超额行 |\n"
        "| **超额 IR**（− 基准） | **-0.08** | ≥0.7 |\n"
        "| **功效/MDE**（α=.05 功率80%） | 超额 IR 最小可探测 **1.55** | n=41 期 |\n"
        "| **PBO** | **0.54** | <0.5 |\n"
        "| **DSR**（最优 top20） | **0.762** | ≥0.95 |\n"
        "| **超额 lift** | **+2.4pp** | >0 |\n\n"
        "## 判定：🟡 保留低配（未达升级门槛）\n",
        encoding="utf-8")
    monkeypatch.setattr(pm, "_guardrail_file_20d", lambda: str(p))
    b = pm._guardrail_block()
    assert '0.18' in b and '-0.08' in b and '1.55' in b and '+2.4pp' in b
    assert '**-**' not in b


def test_guardrail_block_empty_without_20d_file(monkeypatch):
    """无 20d 护栏文件 → 返回空串（宁缺毋滥，不显示错的）。"""
    from ml_services import performance_monitor as pm
    monkeypatch.setattr(pm, "_guardrail_file_20d", lambda: None)
    assert pm._guardrail_block() == ""
    assert pm._guardrail_status() is None


# ── D3 套件：block bootstrap CI / 横截面 IC / 表格主判定（2026-09-27） ──

def test_tables_primary_lift_not_accuracy():
    """四表主判定列 = 超额lift/方向技能（加粗），绝对准确率降为"(参考)"列。"""
    from datetime import datetime, timedelta
    td = (datetime.now() - timedelta(days=3)).strftime('%Y-%m-%d')
    report = generate_monthly_report({'predictions': [
        _pred(target_date=td),
        _pred(target_date=td, predicted_direction='down',
               outcome='wrong', actual_return=-0.01),
    ]})
    assert '| 超额lift | 方向技能 | 准确率(参考) |' in report
    assert '评估以 **超额lift / 方向技能** 为准' in report
    # lift/方向技能加粗（pp 格式）
    import re
    assert re.search(r'\|\s*\*\*[+-]\d+\.\d+pp\*\*', report)
    # 绝对准确率不再作为加粗主列
    assert not re.search(r'\|\s*\*\*\d+\.\d{2}%\*\*', report)


def _big_history(n_days=20, n_stocks=6, start='2026-08-01'):
    """合成 ≥60 条、按日分块的历史（供 bootstrap / 窗口CI）。"""
    from datetime import datetime, timedelta
    base = datetime.strptime(start, '%Y-%m-%d')
    preds = []
    for i in range(n_days):
        d = (base + timedelta(days=i)).strftime('%Y-%m-%d')
        for s in range(n_stocks):
            ret = 0.02 if (i + s) % 3 else -0.01
            preds.append(_pred(
                data_date=d,
                target_date=d,
                stock_code=f'{1000 + s}.HK', horizon=20,
                predicted_direction='up', actual_return=ret,
                outcome='correct' if ret > 0 else 'wrong'))
    return {'predictions': preds}


def test_block_bootstrap_ci_deterministic():
    """≥15 日期块且 ≥60 条 → 返回 CI dict；同 seed 两次结果一致（可复现）。"""
    from ml_services.performance_monitor import _block_bootstrap_ci
    preds = _big_history()['predictions']
    r1 = _block_bootstrap_ci(preds, n_boot=200, seed=42)
    r2 = _block_bootstrap_ci(preds, n_boot=200, seed=42)
    assert r1 is not None and r2 is not None
    assert r1['lift_ci'] == r2['lift_ci']
    lo, hi = r1['lift_ci']
    assert lo <= hi
    assert r1['n_blocks'] >= 15


def test_block_bootstrap_ci_insufficient_sample():
    """样本不足（<15 日期块或 <60 条）→ None，宁可不显示也不错显示。"""
    from ml_services.performance_monitor import _block_bootstrap_ci
    assert _block_bootstrap_ci(_three_horizon_history()['predictions']) is None


def test_cross_sectional_ic():
    """同日 ≥10 只且 prob 与收益单调正相关 → mean_ic 显著为正；截面日不足 → None。"""
    from ml_services.performance_monitor import _cross_sectional_ic
    preds = []
    for i in range(16):                      # 16 个截面日
        d = f'2026-07-{(i % 28) + 1:02d}' if i < 28 else f'2026-08-{i - 27:02d}'
        for s in range(10):                  # 每日 10 只
            prob = 0.30 + 0.04 * s
            preds.append(_pred(
                data_date=d, stock_code=f'{1000 + s}.HK',
                prediction_probability=prob,
                actual_return=prob - 0.5 + 0.01))   # 单调：prob 越高 ret 越大
    ic = _cross_sectional_ic(preds)
    assert ic is not None
    assert ic['mean_ic'] > 0.9
    assert ic['n_days'] == 16
    # 截面日不足 → None
    assert _cross_sectional_ic(preds[:20]) is None


def test_pattern_ranked_by_avg_return_not_win_rate():
    """模式排名按平均收益（D3 禁绝对胜率排名）：收益高的 111 排第一。"""
    preds = []
    for h in (5, 10, 20):
        preds.append(_pred(data_date=_recent(7), horizon=h,
                           predicted_direction='up', outcome='correct',
                           actual_return=0.03))     # 111 模式，收益高
        preds.append(_pred(data_date=_recent(5), horizon=h,
                           predicted_direction='down', outcome='correct',
                           actual_return=-0.02))    # 000 模式，收益低
    report = generate_monthly_report({'predictions': preds})
    i111 = report.find('| 1 | 111 |')
    i000 = report.find('| 2 | 000 |')
    assert i111 > 0 and i000 > 0 and i111 < i000


def test_honest_summary_has_ci_and_ic_lines():
    """诚实摘要必须含 block bootstrap CI 与横截面 IC 行（样本不足时给降级说明）。"""
    report, extra_html = assemble_report(_big_history())
    assert '95%置信区间（重抽样检验' in report
    assert '横截面排名相关性（IC）' in report
    assert '95%置信区间' in extra_html or '样本不足' in extra_html


def _multi_horizon_history(n_days=90, n_stocks=6, start='2026-07-01'):
    """按日分块、每块含 5/10/20 三个周期的历史（供窗口×周期 CI 测试）。"""
    from datetime import datetime, timedelta
    base = datetime.strptime(start, '%Y-%m-%d')
    preds = []
    for i in range(n_days):
        d = (base + timedelta(days=i)).strftime('%Y-%m-%d')
        for h in (5, 10, 20):
            for s in range(n_stocks):
                ret = 0.02 if (i + s) % 3 else -0.01
                preds.append(_pred(
                    data_date=d, target_date=d, horizon=h,
                    stock_code=f'{1000 + s}.HK',
                    predicted_direction='up', actual_return=ret,
                    outcome='correct' if ret > 0 else 'wrong'))
    return {'predictions': preds}


def test_window_bootstrap_ci_9_cells():
    """窗口×周期 9 格均应产出 block bootstrap CI（D3 不确定性可视化）。"""
    from ml_services.performance_monitor import _window_bootstrap_ci, TIME_WINDOWS
    # now 固定在合成数据区间内（见 _ANCHOR）：否则最短窗口失去重叠 → 掉格。
    ci = _window_bootstrap_ci(_multi_horizon_history(), TIME_WINDOWS, now=_ANCHOR)
    assert len(ci) == 9
    for (days, h), v in ci.items():
        assert 'lift_ci' in v and 'ds_ci' in v and v['n_blocks'] >= 15
        assert v['lift_ci'][0] <= v['lift_ci'][1]


def test_window_bar_section_renders_ci_and_guardrail():
    """窗口柱状图节：CI 误差须 + 组合层护栏块均渲染（D3/D2）。"""
    from ml_services.performance_monitor import (
        _window_bootstrap_ci, compute_window_horizon_metrics, TIME_WINDOWS)
    from scripts.performance_charts import generate_window_bar_section
    hist = _multi_horizon_history()
    wm = compute_window_horizon_metrics(hist)
    ci = _window_bootstrap_ci(hist, TIME_WINDOWS, now=_ANCHOR)
    html, atts = generate_window_bar_section(
        wm, ci=ci, guardrail_html='<b>20d 组合层护栏</b>')
    assert '误差须 = 95%置信区间' in html
    assert '20d 组合层护栏' in html
    assert 'perf_window_lift' in atts and 'perf_window_ds' in atts


def test_guardrail_html_summary_renders(monkeypatch, tmp_path):
    """20d 护栏紧凑 HTML：判定/净IR/PBO/DSR/配比齐全，无文件时返回空串。"""
    from ml_services import performance_monitor as pm
    p = _fake_guardrail_md(tmp_path)
    monkeypatch.setattr(pm, "_guardrail_file_20d", lambda: p)
    s = pm._guardrail_html_summary()
    assert '20d 组合层护栏' in s and '可升级' in s and '15–20%' in s
    assert '1.06' in s and '0.47' in s and '0.981' in s
    monkeypatch.setattr(pm, "_guardrail_file_20d", lambda: None)
    assert pm._guardrail_html_summary() == ""


def test_per_horizon_ci_3_horizons():
    """整体雷达：5/10/20 三个周期均应产出 bootstrap CI。"""
    from ml_services.performance_monitor import _per_horizon_ci
    ci = _per_horizon_ci(_multi_horizon_history(), 90, now=_ANCHOR)
    assert set(ci.keys()) == {5, 10, 20}
    for h, v in ci.items():
        assert 'direction_skill' in v and 'lift' in v
        assert v['direction_skill'][0] <= v['direction_skill'][1]


def test_group_bootstrap_ci_per_stock():
    """分组 CI：按 stock_code 分组，方向技能/lift 区间合法。"""
    from ml_services.performance_monitor import _group_bootstrap_ci
    ci = _group_bootstrap_ci(_multi_horizon_history(), 90, 20, 'stock_code', now=_ANCHOR)
    assert ci
    for code, v in ci.items():
        assert 'direction_skill' in v and 'lift' in v
        assert v['direction_skill'][0] <= v['direction_skill'][1]


def test_radar_ci_from_raw_skips_extra_keys():
    """原始 CI → 归一化：仅映射方向技能/超额lift，n_blocks 等被忽略。"""
    from scripts.performance_charts import _radar_ci_from_raw, _group_bounds
    ms = [{'direction_skill': 0.05, 'lift': 0.02, 'avg_return': 0.01}]
    bounds = _group_bounds(ms)
    out = _radar_ci_from_raw(
        {'direction_skill': (0.01, 0.09), 'lift': (-0.01, 0.05), 'n_blocks': 20},
        bounds)
    assert set(out.keys()) == {'方向技能', '超额lift'}
    lo, hi = out['方向技能']
    assert 0 <= lo <= hi <= 100


def test_radar_section_shows_ci_and_significance():
    """板块雷达：传入 CI 后渲染显著/不显著标注 + 护栏块。"""
    from ml_services.performance_monitor import _group_bootstrap_ci
    from scripts.performance_charts import generate_sector_radar_section
    hist = _multi_horizon_history()
    ci = _group_bootstrap_ci(hist, 90, 20, 'sector', now=_ANCHOR)
    if not ci:
        import pytest
        pytest.skip('合成数据样本不足无 CI')
    bundle = {s: {'name': s, 'metrics': m} for s, m in ci.items()}
    # 合成每个板块的 metrics（含 direction_skill/lift）
    for s, v in ci.items():
        bundle[s]['metrics'] = {
            'total_predictions': 120, 'direction_skill': 0.05,
            'lift': 0.02, 'avg_return': 0.01, 'buy_avg_return': 0.01,
            'sharpe_ratio': 0.3}
    html, atts = generate_sector_radar_section(
        bundle, ci=ci, guardrail_html='<b>20d 组合层护栏</b>')
    assert '95%置信区间（重抽样检验' in html
    assert '20d 组合层护栏' in html
    assert '显著' in html or '不显著' in html


# ── 复权口径：fetch_price 优先腾讯 qfq（2026-09-27 修复） ──

def _fake_tencent_qfq_df(closes):
    """构造腾讯 qfq 返回格式（tz-aware UTC 索引 DataFrame）。"""
    import pandas as pd
    idx = pd.DatetimeIndex([f'2026-09-0{i}' for i in range(1, len(closes) + 1)],
                           tz='UTC', name='Date')
    return pd.DataFrame({'Open': closes, 'Close': closes,
                         'High': closes, 'Low': closes, 'Volume': 1000}, index=idx)


def test_fetch_price_prefers_tencent_qfq(monkeypatch):
    """fetch_price 优先腾讯 qfq，精确日期命中返回对应 Close。"""
    import data_services.tencent_finance as tf
    from ml_services import performance_monitor as pm
    monkeypatch.setattr(tf, 'get_hk_stock_data_tencent',
                        lambda code, period_days: _fake_tencent_qfq_df([100.0, 101.5, 102.0]))
    v = pm.fetch_price('0700.HK', '2026-09-03')
    assert v == 102.0
    # 目标日超出现有数据 → 取之前最近交易日
    v2 = pm.fetch_price('0700.HK', '2026-09-04')
    assert v2 == 102.0


def test_fetch_price_falls_back_to_yfinance(monkeypatch):
    """腾讯 qfq 失败时回退 yfinance（未复权兜底）。"""
    import data_services.tencent_finance as tf
    from ml_services import performance_monitor as pm
    monkeypatch.setattr(tf, 'get_hk_stock_data_tencent',
                        lambda code, period_days: None)

    import pandas as pd
    fake_yf = pd.DataFrame(
        {'Open': [100.0], 'High': [102.0], 'Low': [99.0], 'Close': [101.0],
         'Volume': [1000]},
        index=pd.DatetimeIndex([pd.Timestamp('2026-09-03', tz='Asia/Hong_Kong')]))
    monkeypatch.setattr(pm.yf, 'Ticker', lambda code: type(
        'T', (), {'history': lambda self, start=None, end=None, **kw: fake_yf})())
    v = pm.fetch_price('0700.HK', '2026-09-03')
    assert v == 101.0
