import argparse,csv,json
from pathlib import Path
from hiresense import evaluate
p=argparse.ArgumentParser();p.add_argument('--split',choices=['validation','test'],default='validation');p.add_argument('--model',choices=['brief','tuned'],default='brief');args=p.parse_args()
weights=(0.50,0.30,0.20) if args.model=='brief' else (0.10,0.10,0.80)
rows,metrics=evaluate(args.split,weights)
out=Path('reports');out.mkdir(exist_ok=True)
with (out/f'{args.split}_{args.model}_predictions.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/f'{args.split}_{args.model}_metrics.json').write_text(json.dumps({'model':args.model,'weights':weights,'per_job_ndcg_at_5':metrics,'mean_ndcg_at_5':sum(metrics.values())/len(metrics)},indent=2))
print(json.dumps({'model':args.model,'weights':weights,'per_job_ndcg_at_5':metrics,'mean_ndcg_at_5':sum(metrics.values())/len(metrics)},indent=2))
