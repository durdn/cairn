import argparse
import os
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import mlx.core as mx
import numpy as np

from zap.service import local_loader

from .behavior import INSTRUCTION, MODES, OPERATIONS, case, policy, procedure
from .core import Lab, RUNTIME, record


def normalized(x):
    center = x.mean(axis=0)
    scale = float(np.sqrt(np.mean((x-center)**2))) + 1e-5
    return center, scale


def fit(x, base, labels, rank, seed, iterations=320):
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((x.shape[1], rank)) * 0.02).astype(np.float32)
    b = np.zeros((rank, base.shape[1]), dtype=np.float32)
    params = (a,b)
    means = [np.zeros_like(a),np.zeros_like(b)]
    variances = [np.zeros_like(a),np.zeros_like(b)]
    rows = np.arange(len(x))
    for i in range(1,iterations+1):
        reduced = x @ a
        logits = base + reduced @ b
        probs = np.exp(logits-logits.max(axis=1,keepdims=True))
        probs /= probs.sum(axis=1,keepdims=True)
        probs[rows,labels] -= 1
        probs /= len(x)
        grads = (x.T @ (probs @ b.T) + 0.004*a, reduced.T @ probs + 0.004*b)
        for param, m, v, grad in zip(params,means,variances,grads):
            m *= 0.9
            m += 0.1*grad
            v *= 0.999
            v += 0.001*grad*grad
            param -= 0.014*(m/(1-0.9**i))/(np.sqrt(v/(1-0.999**i))+1e-7)
    return a,b


def score(logits, expected, counterpart):
    probs = np.exp(logits-logits.max(axis=1,keepdims=True))
    probs /= probs.sum(axis=1,keepdims=True)
    chosen = logits.argmax(axis=1)
    return {"correct":int((chosen==expected).sum()),"other_policy_correct":int((chosen==counterpart).sum()),
            "n":len(expected),"cross_entropy":float(-np.log(np.maximum(probs[np.arange(len(expected)),expected],1e-30)).mean())}


def stable_case(lab,seed,order,alternate,idx,training):
    mode=idx%4
    rng=np.random.default_rng(seed+idx+(0 if training else 50000))
    item=int(rng.integers(10000,99999))
    templates=(("For request {item}, mode is {mode}. Choose its operation.",
                "The input packet {item} is flagged {mode}. Which operation applies?",
                "Case {item} has the classification {mode}. Select the operation.")
               if training else
               ("Which operation is required when the intake row {item} is marked {mode}?",
                "Determine the action code on the work item {item}, tagged {mode}."))
    text=templates[(idx//4)%len(templates)].format(item=item,mode=MODES[mode])
    return lab.query(text,OPERATIONS),order[mode],alternate[mode]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runtime", type=Path, default=RUNTIME)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--seed", type=int, default=440)
    p.add_argument("--train", type=int, default=96)
    p.add_argument("--test", type=int, default=64)
    p.add_argument("--stable-actions",action="store_true")
    args=p.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    lab=Lab(local_loader(args.runtime,None))
    order=policy(args.seed,"permutation")
    alternate=order[1:]+order[:1]
    prefix=lab.prefix(INSTRUCTION)
    blank=lab.prime(prefix)
    explicit=lab.prime(prefix+lab.output(procedure(order,"permutation",short=True)))
    h_rows=[]; bases=[]; targets=[]; other=[]; control=[]
    artifact_name="stable-action-head" if args.stable_actions else "answer-head"
    log_name="low-rank-actions.jsonl" if args.stable_actions else "low-rank-head.jsonl"
    with (args.run/log_name).open("x") as file:
        record(file,{"event":"settings","study":"low-rank head","order":order,"alternate":alternate,
                     "stable_actions":args.stable_actions,
                     "training_examples":args.train,"test_examples":args.test})
        for i in range(args.train+args.test):
            if args.stable_actions:
                query,y,alt=stable_case(lab,args.seed,order,alternate,i,i<args.train)
            else:
                query,y,alt,_=case(lab,args.seed,"permutation",order,alternate,i,
                                   training=i<args.train)
            result,h=lab.score(lab.clone(blank),query,y)
            with mx.stream(lab.engine.stream):
                h_float=h.astype(mx.float32).reshape(-1)
                mx.eval(h_float)
            h_rows.append(np.asarray(h_float))
            bases.append(np.log(np.maximum(result["p_choices"],1e-30)))
            targets.append(y); other.append(alt)
            if i>=args.train:
                control_case,_=lab.score(lab.clone(explicit),query,y)
                control.append(np.log(np.maximum(control_case["p_choices"],1e-30)))
        hidden=np.array(h_rows,dtype=np.float32)
        base=np.array(bases,dtype=np.float32)
        y=np.array(targets)
        alt=np.array(other)
        tr=slice(None,args.train); test=slice(args.train,None)
        center,scale=normalized(hidden[tr])
        x=(hidden-center)/scale
        record(file,{"event":"low_rank","arm":"base","rank":0,**score(base[test],y[test],alt[test])})
        record(file,{"event":"low_rank","arm":"written_prompt","rank":0,
                     **score(np.array(control),y[test],alt[test])})
        for rank in (1,2,4):
            for label,target,ctl in (("true_policy",y,alt),("opposite_policy",alt,y)):
                a,b=fit(x[tr],base[tr],target[tr],rank,args.seed)
                transformed=base+(x@a)@b
                held=score(transformed[test],target[test],ctl[test])
                trained=score(transformed[tr],target[tr],ctl[tr])
                artifact=args.run/f"{artifact_name}-{label}-r{rank}.npz"
                np.savez_compressed(artifact,a=a.astype(np.float16),b=b.astype(np.float16),
                                    center=center.astype(np.float16),scale=scale)
                with np.load(artifact) as saved:
                    restored_x=(hidden-saved["center"].astype(np.float32))/float(saved["scale"])
                    quant=base+(restored_x@saved["a"].astype(np.float32))@saved["b"].astype(np.float32)
                record(file,{"event":"low_rank","arm":label,"rank":rank,
                             "params":a.size+b.size,"bytes":artifact.stat().st_size,"artifact":artifact.name,
                             "train_correct":trained["correct"],"train_n":trained["n"],
                             "factor_fp16_correct":score(quant[test],target[test],ctl[test])["correct"],
                             **held})


if __name__=="__main__":
    main()
