"""Run from repository root: python -m evaluation.sentiment_benchmark [archive.zip]."""
import argparse
import hashlib
import json
import os
import random
import statistics
import time
import zipfile
from pathlib import Path

from backend.market_ml import ROOT, predict_nb, sentiment, train_nb


def read_samples(archive):
    with zipfile.ZipFile(archive) as data:
        name=next(n for n in data.namelist() if n.endswith("/amazon_cells_labelled.txt") and "__MACOSX" not in n)
        rows=data.read(name).decode("utf-8-sig").splitlines()
    unique={}
    for row in rows:
        text,label=row.rsplit("\t",1)
        key=" ".join(text.lower().split())
        if key not in unique:
            unique[key]=(text,int(label))
        elif unique[key] is not None and unique[key][1]!=int(label):
            unique[key]=None
    return [p for p in unique.values() if p is not None]


def split(samples):
    training,held=[],[]
    for label in [0,1]:
        group=sorted(x for x in samples if x[1]==label)
        random.Random(732+label).shuffle(group)
        cutoff=round(.8*len(group))
        training.extend(group[:cutoff])
        held.extend(group[cutoff:])
    return training,held


def measure(predict,held):
    confusion=[[0,0,0],[0,0,0]]
    elapsed=[]
    for text,truth in held:
        start=time.perf_counter()
        label=predict(text)["label"].lower()
        elapsed.append((time.perf_counter()-start)*1000)
        predicted={"negative":0,"positive":1}.get(label,2)
        confusion[truth][predicted]+=1
    f1=[]
    for label in (0,1):
        correct=confusion[label][label]
        f1.append(2*correct/max(1,sum(confusion[label])+sum(row[label] for row in confusion)))
    return {"macro_f1":round(statistics.mean(f1),4),
            "accuracy":round((confusion[0][0]+confusion[1][1])/len(held),4),
            "confusion":{"columns":["negative","positive","abstain"],"negative":confusion[0],"positive":confusion[1]},
            "median_inference_ms":round(statistics.median(elapsed),4)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",nargs="?",type=Path,default=ROOT/"evaluation/sentiment-labelled.zip")
    args=parser.parse_args()
    samples=read_samples(args.archive)
    training,held=split(samples)
    model=train_nb(training)
    folder=ROOT/"evaluation"
    (folder/"sentiment-nb.json").write_text(json.dumps(model,sort_keys=True),encoding="utf-8")
    results={"dataset":"UCI Sentiment Labelled Sentences, Amazon subset", "source":"https://doi.org/10.24432/C57604",
             "archive_sha256":hashlib.sha256(args.archive.read_bytes()).hexdigest(),"train":len(training),"test":len(held),"seed":732,
             "method":"Deduplicated by casefolded whitespace-normalized text; conflicting labels removed. Stratified holdout.",
             "majority_baseline":measure(lambda _:{"label":"positive" if sum(y for _,y in training)>=len(training)/2 else "negative"},held),
             "multinomial_nb":measure(lambda t:predict_nb(t,model),held)}
    if os.getenv("MARKET_SENTIMENT_MODEL"):
        results["transformer"]=measure(sentiment,held)
    else:
        results["transformer"]={"status":"unavailable","reason":"No local MARKET_SENTIMENT_MODEL configured"}
    (folder/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
