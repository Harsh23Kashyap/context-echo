"""Routing consumes predictions and row IDs, never test labels."""
import hashlib
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score

def probabilities(logits):
    x=np.asarray(logits,dtype=np.float64)
    return expit(x[...,1]-x[...,0])

def top_ids(scores,row_ids,k=102):
    keys=[hashlib.sha256(f'context-echo:{int(i)}'.encode()).hexdigest() for i in row_ids]
    return np.array(sorted(range(len(scores)),key=lambda i:(-float(scores[i]),keys[i]))[:k])

def overlap(a,b):
    a,b=set(a),set(b)
    return len(a&b)/len(a|b)

def agreement_exit(logits_a,logits_b,row_ids):
    a,b=probabilities(logits_a),probabilities(logits_b)
    combined=(a+b)/2
    streak=0;trace=[];chosen=5;reason='depth_cap'
    for depth in range(1,6):
        cross=overlap(top_ids(a[depth-1],row_ids),top_ids(b[depth-1],row_ids))
        previous=overlap(top_ids(combined[depth-1],row_ids),top_ids(combined[depth-2],row_ids)) if depth>1 else None
        stable=depth>1 and cross>=.8 and previous>=.9
        streak=streak+1 if stable else 0
        trace.append(dict(depth=depth,cross_context_jaccard=cross,previous_layer_jaccard=previous,stable=stable,streak=streak))
        if depth>=3 and streak>=2:
            chosen=depth;reason='agreement';break
    return dict(depth=chosen,layer_equivalents=2*chosen,reason=reason,trace=trace,scores=combined[chosen-1])

def metric(labels,scores,row_ids):
    selected=top_ids(scores,row_ids)
    tp=int(np.asarray(labels)[selected].sum())
    return dict(auroc=float(roc_auc_score(labels,scores)),average_precision=float(average_precision_score(labels,scores)),
                precision_at_102=tp/102,recall_at_102=tp/int(np.sum(labels)),true_positive_at_102=tp,
                selected_query_positions=selected.tolist())

def evaluate(labels,a,b,ids):
    pa,pb=probabilities(a),probabilities(b);combined=(pa+pb)/2
    route=agreement_exit(a,b,ids)
    methods={'agreement':(route.pop('scores'),route['layer_equivalents']),
             'pair3':(combined[2],6),'pair4':(combined[3],8),'pair5':(combined[4],10),
             'single5':(pa[4],5),'single10':(pa[9],10),
             'matched_single':(pa[2*route['depth']-1],2*route['depth'])}
    report={name:dict(metrics=metric(labels,s,ids),layer_equivalents=cost) for name,(s,cost) in methods.items()}
    layer=[dict(depth=i+1,single_a=metric(labels,pa[i],ids),single_b=metric(labels,pb[i],ids),paired=metric(labels,combined[i],ids)) for i in range(10)]
    return dict(route=route,methods=report,layers=layer)
