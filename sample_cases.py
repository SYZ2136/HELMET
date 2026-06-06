#!/usr/bin/env python3
"""Sample 20 cases per dataset from ckpt592 eval results for manual inspection."""
import json, os, glob, random

OUT_DIR = '/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET/output/qwen3b_lcft_ckpt592_dp8'
DST = '/root/paddlejob/workspace/env_run/zhangsuyu/paper_packing_helmet/HELMET/output/qwen3b_lcft_ckpt592_dp8/samples_20_per_dataset.txt'
N = 20
random.seed(42)

def short_name(fn):
    base = os.path.basename(fn)
    # match the dataset stem
    for tag in ['alce_asqa', 'alce_qampari', 'json_kv', 'kilt_popqa',
                'msmarco_rerank', 'ruler_niah_mk_2', 'ruler_niah_mk_3', 'ruler_niah_mv']:
        if base.startswith(tag):
            return tag
    return base.split('_')[0]

def fmt(v, maxlen=2000):
    if v is None:
        return 'None'
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    if len(s) > maxlen:
        s = s[:maxlen] + f'...[truncated, total {len(s)} chars]'
    return s

files = sorted(f for f in glob.glob(os.path.join(OUT_DIR, '*.json')) if not f.endswith('.score'))

with open(DST, 'w', encoding='utf-8') as fout:
    fout.write('=' * 100 + '\n')
    fout.write(f'Sample 20 cases per dataset from {OUT_DIR}\n')
    fout.write(f'Showing: question / answer (ground truth) / output (model raw) / parsed_output\n')
    fout.write('=' * 100 + '\n\n')

    for fn in files:
        name = short_name(fn)
        d = json.load(open(fn))
        data = d['data']
        # Metric summary if available
        am = d.get('averaged_metrics', {})
        idxs = sorted(random.sample(range(len(data)), min(N, len(data))))

        fout.write('\n' + '#' * 100 + '\n')
        fout.write(f'# Dataset: {name}  (total={len(data)}, sampled={len(idxs)})\n')
        if am:
            fout.write(f'# averaged_metrics: {json.dumps(am, ensure_ascii=False)}\n')
        fout.write('#' * 100 + '\n')

        for i in idxs:
            s = data[i]
            fout.write(f'\n--- [{name} | idx={i}] ---\n')
            # question
            q = s.get('question') or s.get('query') or s.get('input')
            fout.write(f'[QUESTION]\n{fmt(q, 1500)}\n')
            # ground truth
            gt_keys = ['answer', 'answers', 'outputs', 'qa_pairs', 'possible_answers', 'qrel']
            for k in gt_keys:
                if k in s and s[k] is not None and s[k] != s.get('output'):
                    fout.write(f'[GT.{k}]\n{fmt(s[k], 1500)}\n')
                    break
            # model raw output
            fout.write(f'[MODEL.output]\n{fmt(s.get("output"), 2000)}\n')
            # parsed
            if s.get('parsed_output') is not None and s.get('parsed_output') != s.get('output'):
                fout.write(f'[MODEL.parsed_output]\n{fmt(s.get("parsed_output"), 1500)}\n')
            # per-sample metric (sample-level keys we care about)
            metric_bits = {}
            for k in ('exact_match', 'f1', 'substring_exact_match', 'ruler_recall',
                      'NDCG@10', 'MAP@10', 'Recall@10'):
                if k in s:
                    metric_bits[k] = s[k]
            if metric_bits:
                fout.write(f'[METRICS] {json.dumps(metric_bits, ensure_ascii=False)}\n')
            fout.write(f'[len] input_len={s.get("input_len")} output_len={s.get("output_len")}\n')

print('Wrote:', DST)
