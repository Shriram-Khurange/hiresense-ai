from pathlib import Path
import csv,json,math
BASE=Path(__file__).resolve().parent
def load(name):
 with (BASE/'data'/name).open(newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (BASE/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

import re
resumes=load('resumes.csv');jobs=load('jobs.csv');truth={(r['job_id'],r['resume_id']):int(r['relevance_grade']) for r in load('relevance.csv')};rows=[];metrics={}
for split in ['validation','test']:
 scores={}
 for job in jobs:
  required=set(job['required_skills'].split('|'));ranked=[]
  for resume in resumes:
   if resume['split']!=split:continue
   words=set(re.findall(r'[a-z]+',resume['text'].lower()));matched=sorted(required&words);score=len(matched)/len(required)
   ranked.append((score,resume['resume_id'],matched))
  ranked.sort(key=lambda x:(-x[0],x[1]));k=min(5,len(ranked))
  dcg=sum((2**truth[job['job_id'],r[1]]-1)/math.log2(i+2) for i,r in enumerate(ranked[:k]));ideal=sorted([truth[job['job_id'],r[1]] for r in ranked],reverse=True)[:k];idcg=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(ideal));scores[job['job_id']]=dcg/idcg if idcg else None
  for rank,(score,rid,matched) in enumerate(ranked,1):rows.append(dict(split=split,job_id=job['job_id'],resume_id=rid,rank=rank,score=score,matched_skills='|'.join(matched)))
 metrics[split]=scores
save('rankings.csv',rows);(BASE/'metrics.json').write_text(json.dumps(metrics,indent=2));print('Created rankings.csv and metrics.json')
