"""Offline scoring helpers; predictions must come from your actual evaluator."""
from gt_data_v2 import ROWS, WEIGHTS

def weighted_score(scores):
    applicable=[(k,v) for k,v in scores.items() if k in WEIGHTS and v is not None]
    if any(type(v) is not int or not 0<=v<=5 for k,v in applicable):
        raise ValueError('Expected integer scores from 0 to 5, or None')
    total=sum(WEIGHTS[k] for k,v in applicable)
    return round(sum(WEIGHTS[k]*v/5 for k,v in applicable)*100/total,2) if total else None

def evaluate(predictions, split='test'):
    """predictions: mapping id -> {expected_scores: {...}, gate_expected: ...}.
    Missing or invalid scores count as failures; MAE is over valid predictions only.
    """
    rows=[r for r in ROWS if r['split']==split]
    if not rows: raise ValueError('Unknown split')
    errors=[]; exact=within=expected=gate_ok=present=unexpected=0
    for r in rows:
        p=predictions.get(r['id'],{})
        if r['id'] in predictions: present+=1
        gate_ok+=int(r['id'] in predictions and 'gate_expected' in p and p['gate_expected']==r['gate_expected'])
        for k,gold in r['expected_scores'].items():
            v=p.get('expected_scores',{}).get(k)
            if gold is None:
                unexpected+=int(v is not None)
                continue
            expected+=1
            if type(v) is not int or not 0<=v<=5: continue
            e=abs(gold-v); errors.append(e); exact+=e==0; within+=e<=1
    return dict(rows=len(rows),prediction_coverage=present/len(rows),score_coverage=len(errors)/expected,mae=sum(errors)/len(errors) if errors else None,exact_agreement=exact/expected,within_one_agreement=within/expected,gate_accuracy=gate_ok/len(rows),unexpected_non_null_scores=unexpected)
