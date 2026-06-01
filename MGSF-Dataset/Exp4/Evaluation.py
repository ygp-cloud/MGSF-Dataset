from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Optional
import numpy as np


class EntityEvaluator:

    
    def __init__(self, id2label: Optional[Dict[int, str]] = None):


        entities = []
        ent_type = None
        start = None
        
        for i, tag in enumerate(tags):
            if tag == "O":

                if ent_type is not None:
                    entities.append((ent_type, start, i - 1))
                    ent_type = None
                continue
            

            if "-" not in tag:
                raise ValueError(f"Invalid tag format at position {i}: {tag}")
            
            prefix, etype = tag.split("-", 1)
            
            if prefix == "S":

                entities.append((etype, i, i))
                ent_type = None
                
            elif prefix == "B":

                if ent_type is not None:
                    entities.append((ent_type, start, i - 1))
                ent_type = etype
                start = i
                
            elif prefix == "I":

                continue
                
            elif prefix == "E":

                if ent_type == etype:
                    entities.append((etype, start, i))
                ent_type = None
        

        if ent_type is not None:
            entities.append((ent_type, start, len(tags) - 1))
            
        return entities

    def evaluate(self, gold_seqs: List[List[str]], pred_seqs: List[List[str]]) -> Tuple[Dict, Dict]:

        if len(gold_seqs) != len(pred_seqs):
            raise ValueError(f"Sequence length mismatch: gold={len(gold_seqs)}, pred={len(pred_seqs)}")
        
        gold_entities = []
        pred_entities = []
        

        for gold_seq, pred_seq in zip(gold_seqs, pred_seqs):
            try:
                gold_entities.extend(self.extract_entities(gold_seq))
                pred_entities.extend(self.extract_entities(pred_seq))
            except Exception as e:
                print(f"Error extracting entities: {e}")
                print(f"Gold seq: {gold_seq}")
                print(f"Pred seq: {pred_seq}")
                continue
        

        gold_counter = Counter(gold_entities)
        pred_counter = Counter(pred_entities)
        

        correct_counter = gold_counter & pred_counter
        correct = sum(correct_counter.values())
        
        gold_total = sum(gold_counter.values())
        pred_total = sum(pred_counter.values())
        

        precision = correct / pred_total if pred_total > 0 else 0.0
        recall = correct / gold_total if gold_total > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        overall = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "gold": gold_total,
            "pred": pred_total,
            "correct": correct
        }
        

        type_counter = defaultdict(lambda: {"gold": 0, "pred": 0, "correct": 0})
        
        for ent in gold_entities:
            type_counter[ent[0]]["gold"] += 1
            
        for ent in pred_entities:
            type_counter[ent[0]]["pred"] += 1
            
        for ent, count in correct_counter.items():
            type_counter[ent[0]]["correct"] += count
        

        per_type = {}
        for etype, vals in type_counter.items():
            p = vals["correct"] / vals["pred"] if vals["pred"] > 0 else 0.0
            r = vals["correct"] / vals["gold"] if vals["gold"] > 0 else 0.0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            
            per_type[etype] = {
                "precision": p,
                "recall": r,
                "f1": f,
                "gold": vals["gold"],
                "pred": vals["pred"],
                "correct": vals["correct"]
            }
        
        return overall, per_type

    @staticmethod
    def print_report(overall: Dict, per_type: Dict):

        print("\n" + "="*60)
        print("Entity-level Evaluation (BIOES)")
        print("="*60)
        

        print(f"{'Overall':20s} "
              f"P={overall['precision']:.4f} "
              f"R={overall['recall']:.4f} "
              f"F1={overall['f1']:.4f} "
              f"(Gold={overall['gold']}, Pred={overall['pred']}, Correct={overall['correct']})")
        
        print("\n" + "="*60)
        print("Per Entity Type")
        print("="*60)
        

        print(f"{'Type':20s} {'P(%)':>7s} {'R(%)':>7s} {'F1(%)':>7s} {'Gold':>6s} {'Pred':>6s} {'Corr':>6s}")
        print("-" * 70)
        

        for etype, vals in sorted(per_type.items()):
            print(f"{etype:20s} "
                  f"{vals['precision']*100:7.2f} "
                  f"{vals['recall']*100:7.2f} "
                  f"{vals['f1']*100:7.2f} "
                  f"{vals['gold']:6d} "
                  f"{vals['pred']:6d} "
                  f"{vals['correct']:6d}")
        
        print("="*60)

    @staticmethod
    def get_markdown_report(overall: Dict, per_type: Dict) -> str:

        report = []
        report.append("## Entity-level Evaluation (BIOES)")
        report.append("")
        

        report.append("### Overall Metrics")
        report.append(f"- **Precision**: {overall['precision']:.4f}")
        report.append(f"- **Recall**: {overall['recall']:.4f}")
        report.append(f"- **F1 Score**: {overall['f1']:.4f}")
        report.append(f"- **Gold Entities**: {overall['gold']}")
        report.append(f"- **Predicted Entities**: {overall['pred']}")
        report.append(f"- **Correct Predictions**: {overall['correct']}")
        report.append("")
        

        report.append("### Per Entity Type Metrics")
        report.append("| Type | Precision (%) | Recall (%) | F1 (%) | Gold | Pred | Correct |")
        report.append("|------|--------------|------------|--------|------|------|---------|")
        
        for etype, vals in sorted(per_type.items()):
            report.append(f"| {etype} | "
                         f"{vals['precision']*100:.2f} | "
                         f"{vals['recall']*100:.2f} | "
                         f"{vals['f1']*100:.2f} | "
                         f"{vals['gold']} | "
                         f"{vals['pred']} | "
                         f"{vals['correct']} |")
        
        return "\n".join(report)