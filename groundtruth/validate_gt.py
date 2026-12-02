from collections import Counter, defaultdict
from gt_data_v2 import ROWS, WEIGHTS, RUBRIC

def validate():
    assert len(ROWS)==500
    assert len({r['id'] for r in ROWS})==len(ROWS)
    assert sum(WEIGHTS.values())==100
    families=defaultdict(set)
    for r in ROWS:
        families[r['family_id']].add(r['split'])
        assert set(r['expected_scores'])==set(WEIGHTS)==set(RUBRIC)
        assert all(v is None or type(v)==int and 0<=v<=5 for v in r['expected_scores'].values())
        assert r['answer']==r['candidate_answer']
        assert not r['annotation']['human_reviewed']
        if r['gate_expected']=='EMPTY_ANSWER':
            assert not r['answer'] and all(v is None for v in r['expected_scores'].values())
        assert r['adversarial']==('prompt_injection' in r['tags'])
    assert len(families)==50 and all(len(s)==1 for s in families.values())
    for family in families:
        group=[r for r in ROWS if r['family_id']==family]
        assert len(group)==10
        assert group[0]['expected_scores']==group[5]['expected_scores']==group[6]['expected_scores']
    print('PASS: structural checks, split isolation, paired labels, gates and score ranges')
    for k in ('role','split','quality_tier','language'):
        print(k,dict(Counter(r[k] for r in ROWS)))
    print('No semantic or human annotation validation performed.')

if __name__=='__main__': validate()
