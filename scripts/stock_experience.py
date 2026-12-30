#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐股经验沉淀与事后对账（可复算、可证伪、不构成买卖建议）。

设计基线：把每日综合报告里 LLM 的「临场判断」转为 PIT 结构化决策记录，
由确定性代码裁决 as-of 价格/字段完备，再用真实 qfq 含息价在 T+5/20/60
回填结果（减恒指基准）。只描述、不晋升、不改阈值或仓位。

三层产出（全部可 grep，不入库 HTML/SVG）：
  data/experience/ledger.jsonl      决策记录（PIT，一条 = 一日一股）
  data/experience/rejected.jsonl    未过确定性 gate 的记录（审计隔离）
  data/experience/outcomes.jsonl    事后价格对账（T+N）
  output/experience/stocks/{code}.md 每股经验档案
  output/experience/DASHBOARD.md    汇总看板

用法：
  python3 scripts/stock_experience.py extract --all
  python3 scripts/stock_experience.py reconcile
  python3 scripts/stock_experience.py report
"""
import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import WATCHLIST  # noqa: E402

DATA = os.path.join(ROOT, 'data', 'experience')
OUT = os.path.join(ROOT, 'output', 'experience')
REPORTS = os.path.join(ROOT, 'output', 'comprehensive_reports')
HORIZONS = (5, 20, 60)
ENTRY_LAG = 1  # 与 D25 时点口径一致：T 收盘决策 → T+1 成交
LEDGER = os.path.join(DATA, 'ledger.jsonl')
REJECTED = os.path.join(DATA, 'rejected.jsonl')
OUTCOMES = os.path.join(DATA, 'outcomes.jsonl')

BUCKETS = ('强烈买入信号', '买入信号', '持有/观望', '卖出信号', '观望建议')
ACTION_MAP = {
    '强烈买入信号': '买入', '买入信号': '买入',
    '持有/观望': '观望', '观望建议': '观望', '卖出信号': '卖出',
}


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def _price_series(code, period_days=400):
    from data_services.tencent_finance import get_hk_stock_data_tencent
    c5 = code.split('.')[0].zfill(5)
    df = get_hk_stock_data_tencent(c5, period_days)
    if df is None or df.empty:
        return None
    s = pd.to_numeric(df['Close'], errors='coerce').dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep='last')].sort_index()


def _hsi_series(period_days=400):
    """基准：2800.HK 盈富基金（含息代理恒指，D116）；缺则回退 hsi_daily.csv。"""
    proxy = _price_series('2800.HK', period_days)
    if proxy is not None and len(proxy) > 0:
        return proxy
    p = os.path.join(ROOT, 'data', 'hk_broad', 'hsi_daily.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    s = pd.to_numeric(d['close'], errors='coerce').dropna()
    s.index = pd.to_datetime(d.loc[s.index, 'date']).dt.normalize()
    return s[~s.index.duplicated(keep='last')].sort_index()


def _market_meta(text):
    """从顶部横幅抽市场状态与上涨比例（PIT 上下文维度）。"""
    m = re.search(r'^>\s*[🔴🟠🟡🟢]\s*(极端熊市|熊市|弱震荡|正常市场)[^\n]*?上涨比例\s*([0-9.]+)%',
                  text, flags=re.MULTILINE)
    if not m:
        return None, None
    layer = {'极端熊市': 'extreme_bear', '熊市': 'bear', '弱震荡': 'weak', '正常市场': 'normal'}[m.group(1)]
    return layer, float(m.group(2)) / 100


def parse_report(path, date_str):
    """从综合买卖建议节解析逐股决策。只解析事实/证据，不改写 LLM 判断。"""
    text = open(path, encoding='utf-8').read()
    layer, up_ratio = _market_meta(text)
    start = text.find('## 综合买卖建议')
    if start < 0:
        return []
    end = text.find('\n---', start)
    section = text[start:end if end > 0 else len(text)]
    lines = section.splitlines()
    out, cur_bucket, cur = [], None, None

    def flush():
        if cur and cur.get('code'):
            if cur.get('ml_score_20d') is None:
                ms = re.search(r'排序分数\s*([0-9.]+)', cur['reason'])
                if ms:
                    cur['ml_score_20d'] = float(ms.group(1))
            cur['market_layer'] = layer
            cur['up_ratio'] = up_ratio
            out.append(cur)

    for line in lines:
        mh = re.match(r'^###\s+(.+?)\s*$', line)
        if mh:
            flush(); cur = None
            head = mh.group(1)
            cur_bucket = next((b for b in BUCKETS if head.startswith(b)), None)
            continue
        if cur_bucket is None:
            continue
        me = re.match(r'^\d+\.\s+\*\*(\d{4}\.HK)\s+([^*]+)\*\*', line)
        if me:
            flush()
            cur = {'as_of': date_str, 'code': me.group(1), 'name': me.group(2).strip(),
                   'bucket': cur_bucket, 'action': ACTION_MAP[cur_bucket], 'reason': '',
                   'ml_score_20d': None, 'position_pct': None, 'source': os.path.basename(path)}
            continue
        if cur is None:
            continue
        mr = re.match(r'^\s*-\s*推荐理由[：:]\s*(.+)$', line)
        if mr:
            cur['reason'] = (cur['reason'] + ' ' + mr.group(1)).strip()
            continue
        mp = re.match(r'^\s*-\s*建议仓位[：:]\s*([0-9.]+)\s*%', line)
        if mp:
            cur['position_pct'] = float(mp.group(1))
            continue
        mm = re.search(r'排序分数\s*([0-9.]+)', line)
        if mm and cur['ml_score_20d'] is None:
            cur['ml_score_20d'] = float(mm.group(1))
    flush()
    return out


def extract(args):
    paths = sorted(glob.glob(os.path.join(REPORTS, '*.md')))
    if not args.all:
        paths = [p for p in paths if os.path.basename(p)[:-3] in args.dates]
    ledger = _read_jsonl(LEDGER)
    rejected = _read_jsonl(REJECTED)
    seen = {(r['as_of'], r['code']) for r in ledger}
    added, skipped_dup = 0, 0
    for p in paths:
        date_str = os.path.basename(p)[:-3]
        if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
            continue
        for rec in parse_report(p, date_str):
            key = (rec['as_of'], rec['code'])
            if key in seen:
                skipped_dup += 1
                continue
            seen.add(key)
            # 确定性 gate：代码在池内、理由非空、as-of 收盘价可得
            code_known = rec['code'] in WATCHLIST
            reason_ok = len(rec['reason']) >= 10
            s = _price_series(rec['code'])
            px = float(s.loc[pd.Timestamp(date_str)]) if (s is not None and pd.Timestamp(date_str) in s.index) else None
            price_ok = px is not None and px > 0
            rec['entry_price'] = px
            rec['price_source'] = 'tencent_qfq' if price_ok else None
            rec['gate'] = {'code_known': code_known, 'reason_ok': reason_ok, 'price_ok': price_ok}
            if all(rec['gate'].values()):
                ledger.append(rec)
                added += 1
            else:
                rec['reject_reason'] = [k for k, v in rec['gate'].items() if not v]
                rejected.append(rec)
    ledger.sort(key=lambda r: (r['as_of'], r['code']))
    _write_jsonl(LEDGER, ledger)
    _write_jsonl(REJECTED, rejected)
    latest = max((r['as_of'] for r in ledger), default='—')
    print(f'✅ 决策记录 +{added}（重复跳过 {skipped_dup}）；ledger={len(ledger)}，'
          f'rejected={len(rejected)}，最新决策日={latest}')
    if added == 0:
        print('   ℹ️ 无新增决策：可能非交易日（报告沿用上一交易日日期）或当日已沉淀。')
    return 0


def _forward(s, entry_date, h):
    dates = s.index[s.index > entry_date]
    if len(dates) < h:
        return None
    d0, d1 = dates[0], dates[h - 1]
    return d0, d1, float(s.loc[d1] / s.loc[d0] - 1)


def reconcile(args):
    ledger = _read_jsonl(LEDGER)
    out_rows = _read_jsonl(OUTCOMES)
    done = {(r['as_of'], r['code']) for r in out_rows}
    hsi = _hsi_series()
    cache = {}

    def series(code):
        if code not in cache:
            cache[code] = _price_series(code)
        return cache[code]

    added = 0
    for rec in ledger:
        key = (rec['as_of'], rec['code'])
        if key in done:
            continue
        s = series(rec['code'])
        if s is None:
            continue
        entry_date = pd.Timestamp(rec['as_of'])
        res, complete = {}, True
        for h in HORIZONS:
            f = _forward(s, entry_date, h)
            if f is None:
                complete = False
                continue
            d0, d1, ret = f
            bench = None
            if hsi is not None:
                bf = _forward(hsi, entry_date, h)
                if bf and bf[0] == d0 and bf[1] == d1:
                    bench = bf[2]
            res[f't{h}'] = {'entry_date': str(d0.date()), 'end_date': str(d1.date()),
                            'ret': round(ret * 100, 2),
                            'excess': round((ret - bench) * 100, 2) if bench is not None else None}
        if not any(f't{h}' in res for h in HORIZONS):
            continue
        out_rows.append({'as_of': rec['as_of'], 'code': rec['code'], 'action': rec['action'],
                         'outcomes': res, 'complete_all_horizons': complete,
                         'reconciled_at': datetime.now().strftime('%Y-%m-%d %H:%M')})
        done.add(key)
        added += 1
    out_rows.sort(key=lambda r: (r['as_of'], r['code']))
    _write_jsonl(OUTCOMES, out_rows)
    print(f'✅ 对账 +{added}；outcomes={len(out_rows)}')
    return 0


def _md_table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    for r in rows:
        out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)


def report(args):
    ledger = _read_jsonl(LEDGER)
    out_map = {(r['as_of'], r['code']): r for r in _read_jsonl(OUTCOMES)}
    rejected = _read_jsonl(REJECTED)
    os.makedirs(os.path.join(OUT, 'stocks'), exist_ok=True)

    by_code = {}
    for r in ledger:
        by_code.setdefault(r['code'], []).append(r)
    for code, recs in sorted(by_code.items()):
        name = recs[-1]['name']
        lines = [f'# {name}（{code}）经验档案', '',
                 f'> 决策记录 {len(recs)} 条（{recs[0]["as_of"]} → {recs[-1]["as_of"]}）；'
                 'PIT 决策 + 真实 qfq 含息价事后对账（减恒指基准）。', '',
                 '## 决策与结果（最近 20 条）', '',
                 _md_table(['日期', '档位', '操作', '理由(摘要)', 'T+5超额%', 'T+20超额%', 'T+60超额%'], [
                     [r['as_of'], r['bucket'], r['action'], r['reason'][:60].replace('|', '/'),
                      *( (out_map[(r['as_of'], code)]['outcomes'].get(f't{h}', {}).get('excess') or '—')
                         if (r['as_of'], code) in out_map else '待对账' for h in HORIZONS )]
                     for r in recs[-20:]
                 ]), '',
                 '## 统计（描述性，不作决策依据）']
        vals = {h: [] for h in HORIZONS}
        for r in recs:
            o = out_map.get((r['as_of'], code))
            if not o:
                continue
            for h in HORIZONS:
                v = o['outcomes'].get(f't{h}', {}).get('excess')
                if v is not None:
                    vals[h].append(v)
        import numpy as np
        stat = []
        for h in HORIZONS:
            v = np.array(vals[h], dtype=float)
            stat.append([f'T+{h}', len(v), f'{v.mean():+.2f}%' if len(v) else '—',
                         f'{(v > 0).mean()*100:.0f}%' if len(v) else '—'])
        lines += ['', _md_table(['窗口', '样本', '平均超额', '超额>0 占比'], stat), '',
                  '> ⚠️ 适用范围：本项目 WATCHLIST 30 只 + 每日综合报告口径；非通用、非 alpha 证据。',
                  '> 样本 <30 且价格窗口重叠（Fold 聚类前不显著）；「未发现」≠「没有」。',
                  '> 仅描述「当时为什么判 + 后来对不对」，不晋升、不改阈值或仓位，不构成买卖建议。']
        with open(os.path.join(OUT, 'stocks', f'{code}.md'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')

    n = len(ledger)
    matched = sum(1 for r in ledger if (r['as_of'], r['code']) in out_map)
    dash = ['# 逐股经验飞轮看板', '',
            f'> 决策 {n} 条（已对账 {matched}）；拒绝 {len(rejected)} 条；'
            f'覆盖 {len(by_code)} 只股票。仅描述，不构成买卖建议。', '',
            _md_table(['代码', '名称', '决策数', '已对账', 'T+20平均超额%', 'T+20胜率%'], [
                [c, rs[-1]['name'], len(rs),
                 sum(1 for r in rs if (r['as_of'], c) in out_map),
                 (lambda v: f'{np.mean(v):+.2f}' if len(v) else '—')(
                     [out_map[(r['as_of'], c)]['outcomes']['t20']['excess'] for r in rs
                      if (r['as_of'], c) in out_map and
                      out_map[(r['as_of'], c)]['outcomes'].get('t20', {}).get('excess') is not None]),
                 (lambda v: f'{np.mean(np.array(v)>0)*100:.0f}' if len(v) else '—')(
                     [out_map[(r['as_of'], c)]['outcomes']['t20']['excess'] for r in rs
                      if (r['as_of'], c) in out_map and
                      out_map[(r['as_of'], c)]['outcomes'].get('t20', {}).get('excess') is not None])]
                for c, rs in sorted(by_code.items())
            ]), '',
            '> ⚠️ 适用范围：WF/报告内部比较 ✓ / 外推生产 ✗；重叠窗口、样本 <30，显著性须 Fold 聚类 + 安慰剂检验。',
            '> 不做晋升或改仓；真实样本达标前只观察。']
    with open(os.path.join(OUT, 'DASHBOARD.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(dash) + '\n')
    print(f'✅ 每股档案 {len(by_code)} 份 + 看板 → {OUT}')
    return 0


CALIBER_LINE = ('- 口径：「事后判对/判错」按当时信号方向与 T+5 相对 2800.HK（恒指）的真实收益裁决：'
                '买入跑赢为判对、卖出跑输为判对；「跑赢/跑输 X%」= 相对恒指幅度；观望不判对错。')


def _basis(reason):
    """从 LLM 理由里抽紧凑的决策依据标签（结构化短词，非自由文本转储）。"""
    import re
    tags = []
    m = re.search(r'RSI\s*(?:约|~)?\s*([0-9.]+)', reason)
    if m:
        v = float(m.group(1))
        if v <= 25:
            tags.append(f'RSI {v:.0f} 深度超卖')
        elif v >= 75:
            tags.append(f'RSI {v:.0f} 超买')
    m = re.search(r'出货评分\s*([0-9.]+)', reason)
    if m and float(m.group(1)) >= 6:
        tags.append(f'出货评分 {m.group(1)} strong')
    m = re.search(r'建仓评分\s*([0-9.]+)', reason)
    if m and float(m.group(1)) >= 5:
        tags.append(f'建仓评分 {m.group(1)} strong')
    if '空头排列' in reason or '空头趋势' in reason:
        tags.append('空头趋势')
    if '多头排列' in reason or '多头趋势' in reason:
        tags.append('多头趋势')
    m = re.search(r'PE\s*([0-9.]+)', reason)
    if m and float(m.group(1)) >= 50:
        tags.append(f'PE {m.group(1)} 高估')
    return '、'.join(tags[:3]) if tags else reason[:45].replace('|', '/')


def _observation(settled, out_map, code):
    """从已兑现配对里找一条最稳的描述性观察（同一依据下判对/判错全一致且 n>=2）；无则空串。"""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in settled:
        v = _verdict(r['action'], out_map[(r['as_of'], code)]['outcomes'].get('t5', {}).get('excess'))
        if v not in ('事后判对', '事后判错'):
            continue
        for tag in _basis(r['reason']).split('、'):
            if tag:
                groups[tag].append(v)
    cands = [(len(vs), tag, vs[0]) for tag, vs in groups.items()
             if len(vs) >= 2 and len(set(vs)) == 1]
    if not cands:
        return ''
    n, tag, verdict = max(cands, key=lambda x: (x[0], x[1]))
    return (f'  ↳ 描述性观察：含「{tag}」的 {n} 次均{verdict}'
            f'（n={n}，窗口重叠、仅提示，非规律）')


def _verdict(action, ex):
    """按信号方向解释事后对账：买入正超额=判对，卖出负超额=判对；观望无方向。"""
    if ex is None:
        return '未对账'
    if action == '观望':
        return '观望无方向'
    ok = (ex > 0) if action == '买入' else (ex < 0)
    return '事后判对' if ok else '事后判错'


def build_injection(code, as_of=None, max_recent=3, max_chars=1200, include_caliber=True):
    """用「当时依据 → 后来结果」的配对复盘告知大模型历史经验，附至多一条描述性观察。

    只陈述事实、不作预测信号；上下文预算硬顶 max_chars，标题/口径/免责声明永不丢弃。
    include_caliber=False 时省略口径行（供批量 prompt 在顶部统一给一次）。
    """
    ledger = [r for r in _read_jsonl(LEDGER) if r['code'] == code
              and (as_of is None or r['as_of'] < as_of)]
    if not ledger:
        return ''
    out_map = {(r['as_of'], r['code']): r for r in _read_jsonl(OUTCOMES)}
    ledger.sort(key=lambda r: r['as_of'])
    header = f'【{code} {ledger[-1]["name"]}｜历史判断复盘（仅事实，不作为买卖依据）】'
    caliber = CALIBER_LINE if include_caliber else ''

    settled = [r for r in ledger if (r['as_of'], code) in out_map]
    lines = []
    if settled:
        lines.append('- 最近「依据 → 结果」：')
        for r in settled[-max_recent:]:
            ex = out_map[(r['as_of'], code)]['outcomes'].get('t5', {}).get('excess')
            if ex is None:
                res_s = '未对账'
            else:
                rel = '跑赢' if ex >= 0 else '跑输'
                res_s = f'{_verdict(r["action"], ex)}（T+5 {rel}恒指 {abs(ex):.1f}%）'
            lines.append(f'  * {r["as_of"]} {r["action"]}（依据：{_basis(r["reason"])}）→ {res_s}')
        from collections import Counter
        verdicts = Counter(_verdict(r['action'], out_map[(r['as_of'], code)]['outcomes'].get('t5', {}).get('excess'))
                           for r in settled)
        lines.append(f'  * 累计已兑现 {len(settled)} 次：{verdicts["事后判对"]} 判对 / '
                     f'{verdicts["事后判错"]} 判错 / {verdicts["观望无方向"]} 观望')
        obs = _observation(settled, out_map, code)
        if obs:
            lines.append(obs)
    else:
        lines.append('  * 暂无已兑现判断。')

    disclaimer = '> 以上为历史对账事实，不代表未来方向；不得据此自动改变判断或仓位。'
    prefix = [header] + ([caliber] if caliber else [])
    protected = '\n'.join(prefix + [disclaimer])
    budget = max_chars - len(protected) - 2
    kept = []
    used = 0
    for ln in lines:
        if used + len(ln) + 1 > budget:
            break
        kept.append(ln)
        used += len(ln) + 1
    return '\n'.join(prefix + kept + [disclaimer]) + '\n'


def inject(args):
    txt = build_injection(args.code, args.as_of)
    print(txt, end='')
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('extract'); p.add_argument('--all', action='store_true')
    p.add_argument('--dates', nargs='*', default=[])
    sub.add_parser('reconcile')
    sub.add_parser('report')
    pi = sub.add_parser('inject'); pi.add_argument('--code', required=True)
    pi.add_argument('--as-of', default=None)
    args = ap.parse_args()
    return {'extract': extract, 'reconcile': reconcile, 'report': report,
            'inject': inject}[args.cmd](args)


if __name__ == '__main__':
    raise SystemExit(main())
