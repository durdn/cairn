import argparse
import json
import random
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from zap.native import NativeState, VERSIONS
from zap.service import local_loader

from .core import Lab, RUNTIME, Tape, record, token_hash

MODES = ["Dawn", "Rain", "Frost", "Moss"]
OPERATIONS = ["keep the order", "reverse the order", "move the first character to the end",
              "swap the first pair and swap the last pair"]
ZAP_OPTIONS = [
    "Zap the source and rely on the recorded note.",
    "Keep the source and make the missing note.",
    "Keep the source for the upcoming exact work.",
    "Read the source before deciding whether to zap.",
]
ZAP_CUES = [
    "The source is active, the important fact is in a reliable note, and no upcoming task needs exact source wording.",
    "The source has been read, important information has not been recorded, and no exact follow-up is pending.",
    "The source is active, a note exists, and upcoming work needs exact source wording.",
    "The source is present but has not been read or assessed.",
]
INSTRUCTION = ("Follow the local procedure card. Work out the outcome for the current case. "
               "Answer only in the requested format.")
INERT = " I will apply the procedure to the next case."
PADDING = ("This fictional handbook has a reading checklist and idle housekeeping text. "
           "The checklist provides no case routing information. ")


def policy(seed, family):
    if family == "zap":
        return list(range(4))
    return random.Random(seed + 958).sample(range(4), 4)


def procedure(order, family, short=False):
    if family == "zap":
        return "Zap procedure:\n" + "\n".join(
            f"{cue} {'Action:' if short else 'When those conditions hold, the required next action is:'} "
            f"{ZAP_OPTIONS[order[i]]}" for i,cue in enumerate(ZAP_CUES)
        )
    heading = "Make the requested transformation of four characters. The mode determines the operation."
    return heading + "\n" + "\n".join(
        f"{mode}: {OPERATIONS[order[i]]}." + ("" if short else
            " Work from the current input. Return only the final transformed string.")
        for i,mode in enumerate(MODES)
    )


def case(lab, seed, family, order, alternate, idx, training=False):
    rng = random.Random(seed * 521 + idx + (100000 if training else 200000))
    mode = idx % 4
    if family == "zap":
        settings = ("a large archival README", "a load test report", "a config listing", "a local text export")
        kind = settings[(idx // 4 + mode) % 4]
        variants = [
            f"For {kind}, you took accurate notes and read it already. Everything ahead can use those notes.",
            f"You already read {kind} and can paraphrase the key facts, but you haven't written any notes.",
            f"You need to quote bytes verbatim from {kind} in the next task. A summary is already written.",
            f"The latest tool output contains {kind}; you have not looked through the actual text yet.",
        ]
        scenario = ZAP_CUES[mode] if training else variants[mode]
        options = list(ZAP_OPTIONS)
        query = scenario + " What should you do next?"
    else:
        value = "".join(rng.sample("ABCDEFGHJKLMNPQRSTUVWXY", 4))
        options = [value, value[::-1], value[1:]+value[0], value[1]+value[0]+value[3]+value[2]]
        query = f"Mode {MODES[mode]}. Transform {value} under the procedure."
        if idx // 4 % 2:
            query = f"The input row contains {value}, flagged {MODES[mode]}. Which output is correct?"
    correct = options[order[mode]]
    alternate_correct = options[alternate[mode]]
    rng.shuffle(options)
    expected = options.index(correct)
    other = options.index(alternate_correct)
    return lab.query(query, options), expected, other, options


def feedback_bank(lab, prefix, source, visible, seed, family, order, alternate, steps,
                  feedback=True, judge_file=None, label="iterative"):
    tape = lab.prime(prefix+source)
    states = {}
    first = lab.append(lab.clone(tape), visible)
    states[0], _ = lab.zap(first, (len(prefix),len(prefix)+len(source)))
    for step in range(1, steps+1):
        query, expected, _, options = case(lab,seed,family,order,alternate,step-1,training=True)
        result, _ = lab.score(tape,query,expected,commit=True)
        if feedback:
            charged = ("Practice feedback. The correct output for just-finished case was "
                       + options[expected] + ".")
            tape = lab.append(tape,lab.message("tool",charged,name="practice_feedback"))
        else:
            charged = "That practice case is finished."
            tape = lab.append(tape,lab.message("tool",charged,name="practice_feedback"))
        boundary = len(tape.ids)
        tape = lab.append(tape,visible)
        tape, _ = lab.zap(tape,(len(prefix),boundary))
        if judge_file is not None:
            record(judge_file,{"event":"training_turn","family":family,"seed":seed,"arm":label,"step":step,
                              "tokens_removed":boundary-len(prefix),
                              "active_tokens":len(tape.ids),"selected":result["selected"],
                              "correct":result["correct"],"p_correct":result["p_correct"]})
        if step in {1,4,steps}:
            states[step] = lab.clone(tape)
    return states


def evaluate(lab, tape, file, seed, family, arm, order, alternate, trials):
    starting = token_hash(tape.ids)
    for i in range(trials):
        query, expected, other, options = case(lab,seed,family,order,alternate,i)
        score, _ = lab.score(lab.clone(tape),query,expected)
        record(file,{"event":"behavior","arm":arm,"family":family,"seed":seed,"test":i,
                     "mode":i%4,"expected":expected,"alternate":other,"options":options,
                     "alternate_correct":score["selected"]==other,"tokens":len(tape.ids),
                     "starting_hash":starting,**score})


def save_bank(lab, tape, output, metadata):
    with mx.stream(lab.engine.stream):
        tensors = {}
        for idx, cache in enumerate(tape.state.cache):
            if idx in lab.engine.global_slots:
                tensors[f"{idx}.k"] = cache.keys[:, :, :cache.offset]
                tensors[f"{idx}.v"] = cache.values[:, :, :cache.offset]
            else:
                for slot,value in enumerate(cache.cache):
                    if value is not None:
                        tensors[f"{idx}.{slot}"] = value
        data = {**metadata,"runtime":VERSIONS,"layout":lab.engine.layout,"ids":tape.ids,
                "ids_hash":token_hash(tape.ids)}
        mx.save_safetensors(str(output), tensors, {"manifest":json.dumps(data,separators=(",",":"))})


def load_bank(lab, path, checkpoint):
    with mx.stream(lab.engine.stream):
        tensors, file_metadata = mx.load(str(path), return_metadata=True)
        md = json.loads(file_metadata["manifest"])
        if (md["runtime"] != VERSIONS or [tuple(row) for row in md["layout"]] != lab.engine.layout
                or md["checkpoint"] != checkpoint or md["ids_hash"] != token_hash(md["ids"])):
            raise ValueError("cartridge does not match the pinned model and layout")
        caches = lab.engine.model.make_cache()
        for label, array in tensors.items():
            cache_idx, slot = label.split(".")
            idx = int(cache_idx)
            if idx in lab.engine.global_slots:
                if array.ndim != 4 or array.shape[0] != 1 or array.shape[2] != len(md["ids"]):
                    raise ValueError("cartridge global rows do not match its token timeline")
                cache = caches[idx]
                cache.offset = len(md["ids"])
                if slot == "k":
                    cache.keys = array
                elif slot == "v":
                    cache.values = array
                else:
                    raise ValueError("invalid global slot")
            else:
                caches[idx][int(slot)] = array
        for idx in lab.engine.global_slots:
            if caches[idx].keys is None or caches[idx].values is None:
                raise ValueError("cartridge is missing global cache entries")
        return Tape(md["ids"], NativeState(caches)), md


def run(lab, seed, family, args, file):
    order = policy(seed, family)
    alternate = order[1:] + order[:1]
    prefix = lab.prefix(INSTRUCTION)
    source = lab.message("tool", procedure(order,family) + "\n" + PADDING*12, name="read")
    other_source = lab.message("tool", procedure(alternate,family) + "\n" + PADDING*12, name="read")
    first = lab.prime(prefix+source)
    visible = lab.repeat(INERT,args.carrier_tokens)
    text = lab.output(procedure(order, family, short=True))
    evaluate(lab,first,file,seed,family,"full_rule",order,alternate,args.tests)
    evaluate(lab,lab.prime(prefix+text),file,seed,family,"written_rule",order,alternate,args.tests)
    evaluate(lab,lab.prime(prefix+visible),file,seed,family,"clean_carrier",order,alternate,args.tests)
    distill=lab.message("user", "Write the procedure as a short reusable rule card. Cover all four cases. "
                               "Give the exact operation or decision for each. Leave out examples and background.")
    reduced,recipe,answer,_=lab.generate(lab.clone(first),distill,256,force_text=True)
    rule_bank,_=lab.zap(reduced,(len(prefix),len(prefix)+len(source)+len(distill)))
    evaluate(lab,rule_bank,file,seed,family,"distilled_rule",order,alternate,args.tests)
    evaluate(lab,lab.prime(prefix+recipe),file,seed,family,"replayed_distilled_rule",order,alternate,args.tests)
    record(file,{"event":"distilled_rule","family":family,"seed":seed,"text":answer,"tokens":len(recipe)})
    learned = feedback_bank(lab,prefix,source,visible,seed,family,order,alternate,8,judge_file=file)
    for step in (0,1,4,8):
        evaluate(lab,learned[step],file,seed,family,f"iterative_{step}",order,alternate,args.tests)
    uninformed = feedback_bank(lab,prefix,source,visible,seed,family,order,alternate,8,
                              feedback=False,judge_file=file,label="without_feedback")
    evaluate(lab,uninformed[8],file,seed,family,"without_feedback",order,alternate,args.tests)
    wrong = feedback_bank(lab,prefix,other_source,visible,seed,family,alternate,order,8)
    evaluate(lab,wrong[8],file,seed,family,"alternate_cartridge",order,alternate,args.tests)
    if seed == args.first_seed:
        path = args.run / f"{family}-carrier.safetensors"
        save_bank(lab,learned[8],path,{
            "seed":seed,"family":family,"order":order,"alternate":alternate,
            "checkpoint":args.checkpoint,"prefix_hash":token_hash(prefix),
            "prefix_tokens":len(prefix),"carrier_tokens":len(visible),"tests":args.tests})
        record(file,{"event":"cartridge_saved","family":family,"file":path.name,
                     "variant":"latent_practice",
                     "bytes":path.stat().st_size,"context_tokens":len(learned[8].ids),
                     "carrier_tokens":len(visible),"prefix_tokens":len(prefix),
                     "written_rule_tokens":len(text)})
        validation=[]
        for i in range(40,48):
            query,expected,_,_=case(lab,seed,family,order,alternate,i)
            verdict,_=lab.score(lab.clone(rule_bank),query,expected)
            validation.append(verdict["correct"])
        rule_origin="model-written"
        if sum(validation)<7:
            rule_bank=lab.prime(prefix+text)
            recipe=text
            rule_origin="exact written rule"
            validation=[]
            for i in range(40,48):
                query,expected,_,_=case(lab,seed,family,order,alternate,i)
                verdict,_=lab.score(lab.clone(rule_bank),query,expected)
                validation.append(verdict["correct"])
        if sum(validation)>=7:
            path=args.run/f"{family}-rule-card.safetensors"
            rule_text=answer if rule_origin=="model-written" else procedure(order,family,short=True)
            path.with_suffix(".txt").write_text(rule_text.strip()+"\n")
            save_bank(lab,rule_bank,path,{
                "seed":seed,"family":family,"order":order,"alternate":alternate,
                "checkpoint":args.checkpoint,"prefix_hash":token_hash(prefix),"prefix_tokens":len(prefix),
                "carrier_tokens":len(recipe),"tests":args.tests,"variant":"validated_rule_card",
                "rule_origin":rule_origin})
            record(file,{"event":"cartridge_saved","family":family,"variant":"validated_rule_card",
                         "file":path.name,"bytes":path.stat().st_size,"context_tokens":len(rule_bank.ids),
                         "carrier_tokens":len(recipe),"prefix_tokens":len(prefix),
                         "written_rule_tokens":len(text),"validation_correct":sum(validation),
                         "rule_origin":rule_origin})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=440)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--tests", type=int, default=12)
    parser.add_argument("--carrier-tokens", type=int, default=64)
    parser.add_argument("--family", choices=("permutation","zap"), default="permutation")
    parser.add_argument("--reload", type=Path)
    args = parser.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    config = args.runtime / "models/Inkling-2-Mini/config.json"
    args.checkpoint = sha256(config.read_bytes()).hexdigest()
    lab = Lab(local_loader(args.runtime,None))
    if args.reload:
        tape, md = load_bank(lab,args.reload,args.checkpoint)
        if md["prefix_hash"] != token_hash(lab.prefix(INSTRUCTION)):
            raise ValueError("cartridge was trained with a different system prefix")
        variant=md.get("variant","latent_practice")
        stem=md["family"] if variant=="latent_practice" else md["family"]+"-rule"
        name="reloaded_cartridge" if variant=="latent_practice" else "reloaded_rule_card"
        with (args.run/f"{stem}-reload.jsonl").open("x") as f:
            evaluate(lab,tape,f,md["seed"],md["family"],name,
                     md["order"],md["alternate"],md["tests"])
        return
    with (args.run/f"behavior-{args.family}-{args.first_seed}.jsonl").open("x") as f:
        record(f,{"event":"settings","study":"behavior","family":args.family,"seeds":args.seeds,
                  "tests":args.tests,"carrier_tokens":args.carrier_tokens,"first_seed":args.first_seed})
        for seed in range(args.first_seed,args.first_seed+args.seeds):
            started=perf_counter()
            run(lab,seed,args.family,args,f)
            print(f"behavior {args.family} seed {seed}: {perf_counter()-started:.1f}s",flush=True)


if __name__ == "__main__":
    main()
