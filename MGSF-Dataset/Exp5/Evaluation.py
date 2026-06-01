from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Optional

def extract_entities(tags: List[str]) -> List[Tuple[str, int, int]]:

    entities = []
    ent_type, start = None, None

    for i, tag in enumerate(tags):
        if tag == "O":
            if ent_type is not None:
                entities.append((ent_type, start, i - 1))
                ent_type, start = None, None
            continue
        if "-" not in tag:
            continue
        prefix, t = tag.split("-", 1)
        if prefix == "S":
            entities.append((t, i, i))
        elif prefix == "B":
            ent_type, start = t, i
        elif prefix == "E":
            if ent_type == t:
                entities.append((t, start, i))
            ent_type, start = None, None
        elif prefix == "I":
            continue
    if ent_type is not None:
        entities.append((ent_type, start, len(tags)-1))
    return entities

def boundary_error_rate(true_seqs: List[List[str]], pred_seqs: List[List[str]]) -> float:
    total_error, total_entities = 0.0, 0
    for t_seq, p_seq in zip(true_seqs, pred_seqs):
        t_ents = extract_entities(t_seq)
        p_ents = extract_entities(p_seq)
        p_map = {(typ, s): (s, e) for typ, s, e in p_ents}
        for typ, s, e in t_ents:
            if (typ, s) in p_map:
                ps, pe = p_map[(typ, s)]
                error = abs(s-ps) + abs(e-pe)
                length = max(1, e-s+1)
                total_error += error / length
            else:
                total_error += 1.0
            total_entities += 1
    return total_error / total_entities if total_entities > 0 else 0.0

class EntityEvaluator:
    def __init__(self, id2label: Optional[Dict[int, str]] = None):
        self.id2label = id2label

    @staticmethod
    def extract_entities(tags: List[str]) -> List[Tuple[str,int,int]]:
        return extract_entities(tags)

    def evaluate(self, gold_seqs: List[List[str]], pred_seqs: List[List[str]]):
        gold_entities, pred_entities = [], []
        for g_seq, p_seq in zip(gold_seqs, pred_seqs):
            gold_entities.extend(self.extract_entities(g_seq))
            pred_entities.extend(self.extract_entities(p_seq))
        gold_counter = Counter(gold_entities)
        pred_counter = Counter(pred_entities)
        correct_counter = gold_counter & pred_counter

        correct = sum(correct_counter.values())
        gold_total = sum(gold_counter.values())
        pred_total = sum(pred_counter.values())

        precision = correct / pred_total if pred_total>0 else 0.0
        recall = correct / gold_total if gold_total>0 else 0.0
        f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0

        overall = {"precision":precision, "recall":recall, "f1":f1,
                   "gold":gold_total, "pred":pred_total, "correct":correct}

        type_counter = defaultdict(lambda: {"gold":0,"pred":0,"correct":0})
        for ent in gold_entities:
            type_counter[ent[0]]["gold"] += 1
        for ent in pred_entities:
            type_counter[ent[0]]["pred"] += 1
        for ent, count in correct_counter.items():
            type_counter[ent[0]]["correct"] += count

        per_type = {}
        for typ, vals in type_counter.items():
            p = vals["correct"]/vals["pred"] if vals["pred"]>0 else 0.0
            r = vals["correct"]/vals["gold"] if vals["gold"]>0 else 0.0
            f = 2*p*r/(p+r) if (p+r)>0 else 0.0
            per_type[typ] = {"precision":p,"recall":r,"f1":f,
                             "gold":vals["gold"],"pred":vals["pred"],"correct":vals["correct"]}
        return overall, per_type
