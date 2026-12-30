from hiresense import load_dataset, rank_candidates

def main():
    resumes,jobs,aliases=load_dataset()
    job=jobs[0]
    original=[r for r in resumes if r['split']=='test'][:1]
    altered=[dict(original[0],text=original[0]['text'].replace('Anonymous candidate R001', 'Name: Completely Different Display Label').replace('Project:', 'Email: fake.person@example.org\nPhone: +1 202 555 0101\nProject:'))]
    a=rank_candidates(job,original,aliases)[0]
    b=rank_candidates(job,altered,aliases)[0]
    assert a['score']==b['score'], (a['score'],b['score'])
    assert a['matched_skills']==b['matched_skills']
    print('PASS: display name and contact-like strings do not change score or skill matches.')
if __name__=='__main__': main()
