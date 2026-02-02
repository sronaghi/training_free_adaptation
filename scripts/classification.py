import os, re, time, random, argparse
import torch
import pandas as pd
from datetime import datetime
from typing import List, Dict
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer
from any_model import load_any_model


DATASET_PATHS = {
    "mednli": "/share/pi/ema2016/users/sronaghi/proxy_tuning/datasets/mednli/test_reason_first.jsonl",
    "mtsample_specialty": "/share/pi/ema2016/users/sronaghi/proxy_tuning/datasets/mtsample_specialty/test_reason_first.jsonl",
    "fall_event_extraction": "/share/pi/ema2016/users/sronaghi/proxy_tuning/datasets/fall_event_extraction/test_reason_first.jsonl",
    "clip": "/share/pi/ema2016/users/sronaghi/proxy_tuning/datasets/clip/test_reason_first.jsonl",
}

LABELS = {
"mednli": ['entailment', 'contradiction', 'neutral'],
    "mtsample_specialty": ['Surgery', 'Allergy / Immunology', 'Sleep Medicine', 'Pediatrics - Neonatal', 'SOAP / Chart / Progress Notes', 'Bariatrics', 'Pain Management', 'Lab Medicine - Pathology', 'Dermatology', 'Orthopedic', 'Dentistry', 'Psychiatry / Psychology', 'General Medicine', 'Office Notes', 'Letters', 'Neurosurgery', 'Radiology', 'Cosmetic / Plastic Surgery', 'Nephrology', 'Diets and Nutritions', 'Chiropractic', 'Gastroenterology', 'Cardiovascular / Pulmonary', 'Speech - Language', 'Hospice - Palliative Care', 'Autopsy', 'Endocrinology', 'Emergency Room Reports', 'Discharge Summary', 'ENT - Otolaryngology', 'Urology', 'Physical Medicine - Rehab', 'Neurology', 'Podiatry', 'Ophthalmology', 'Rheumatology', 'IME-QME-Work Comp etc.', 'Hematology - Oncology', 'Consult - History and Phy.', 'Obstetrics / Gynecology'], 
    "fall_event_extraction": ['fall', 'no fall'],
    "clip": ['Patient Instructions', 'Appointment', 'Medications', 'Lab', 'Procedure', 'Imaging', 'Other', 'None']
    
}

LOCAL_RESULTS_DIR = "/share/pi/ema2016/users/sronaghi/proxy_tuning/results"


def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

START_DATE = datetime.now().strftime("%Y%m%d")


def main(args):
   
    start_time = time.time()
    random.seed(42)
    
    save_dir = f"{LOCAL_RESULTS_DIR}/{args.dataset}"
    
    ensure_dir(save_dir)
    ensure_dir(LOCAL_RESULTS_DIR)
    
    
    if args.test_sft:
        base_name = f"{args.dataset}_{args.percent}"
        print("base_name: ", base_name)
    else:
        base_name = args.base_name
        
    any_model = load_any_model(
        load_in_4bit=args.load_in_4bit,
        base_name=base_name,
        expert_name=args.expert_name,
        antiexpert_name=args.antiexpert_name,
        alpha=args.alpha,
        proxy=args.is_proxy,
        unite=args.is_unite,
        test_sft=args.test_sft, 

    )
    
    
    read_kwargs = dict(lines=True)
    if not args.dataset_multi_label:
        read_kwargs["dtype"] = {"gold": str}
    test_df = pd.read_json(DATASET_PATHS[args.dataset], **read_kwargs)
    
    test_data = test_df.to_dict("records")
    N = min(args.max_examples, len(test_data))
    test_data = random.sample(test_data, N)

    prompts = [example["prompt"] for example in test_data]
    
    generations = []
    
    all_logit_results = []
    for prompt_text in prompts:
        generation, logit_results = any_model.generate(
            prompt = prompt_text,
            max_new_tokens = args.max_new_tokens,
            alpha = args.alpha, 
            return_logits_for_analysis = args.return_logits_for_analysis,
            score_type = args.score_type,
            k = args.k,
            unite = args.is_unite,
            proxy = args.is_proxy,
            labels=LABELS[args.dataset],
            constrained_decoding=args.constrained_decoding,
            multi_label_dataset=args.dataset_multi_label, 
        )
        generations.append(generation)
        all_logit_results.append(logit_results)
        
    
    ensure_dir(os.path.join(save_dir, "logits_analysis"))
    if args.is_proxy and all_logit_results and args.return_logits_for_analysis:
        torch.save(all_logit_results, f"{save_dir}/logits_analysis/logits_{base_name}_base_{args.expert_name}_expert_{args.antiexpert_name}_anti_{START_DATE}.pkl")
        print(f"wrote to {save_dir}/logits_analysis/logits_{base_name}_base_{args.expert_name}_expert_{args.antiexpert_name}_anti_{START_DATE}.pkl")
        
            
    records = [
        {
            "task_id":   ex["task_id"],
            "prompt":    ex["prompt"],
            "generation": generation,   
            "gold":      ex["gold"],
        }
        for ex, generation in zip(test_data, generations)
    ]
    
    ensure_dir(os.path.join(save_dir, "outputs"))
    predictions_out_path = os.path.join(f"{save_dir}/outputs", f"predictions_{base_name}_base_{args.expert_name}_expert_{args.antiexpert_name}_anti_{args.alpha}_alpha_{START_DATE}.jsonl")
    pd.DataFrame(records).to_json(predictions_out_path, orient="records", lines=True)
    print(f"wrote to {predictions_out_path}")
  
    if args.dataset_multi_label:
        def as_list(x): return x if isinstance(x, list) else [x]
        y_true = [as_list(r["gold"]) for r in records]
        y_pred = [as_list(r["generation"]) for r in records]
        mlb = MultiLabelBinarizer(classes=LABELS[args.dataset])
        Y_true = mlb.fit_transform(y_true)
        print("Y_true: ", Y_true)
        Y_pred = mlb.transform(y_pred)
        print("Y_pred: ", Y_pred)
        acc = accuracy_score(Y_true, Y_pred)
        f1  = f1_score(Y_true, Y_pred, average="macro", zero_division=0)
    else:
        y_true = [r["gold"] for r in records]
        y_pred = [r["generation"] for r in records]
        print("y_true: ", y_true)
        print("y_pred: ", y_pred)
        acc = accuracy_score(y_true, y_pred)
        f1  = f1_score(y_true, y_pred, labels=LABELS[args.dataset], average="macro", zero_division=0)

    elapsed = time.time() - start_time  
    row = {
        "dataset": args.dataset,
        "base":        base_name,
        "expert":     args.expert_name,
        "anti_expert": args.antiexpert_name,
        "test_sft": args.test_sft,
        "percent": args.percent,
        "proxy": args.is_proxy,
        "unite": args.is_unite,
        "alpha": args.alpha,
        "constrained_decoding": args.constrained_decoding,
        "max_new_tokens": args.max_new_tokens,
        "max_examples": args.max_examples, 
        "accuracy":    round(acc, 4),
        "macro_f1":    round(f1, 4),
        "runtime_sec": round(elapsed, 2),
        "run_date": START_DATE,
    }

    csv_path = os.path.join(LOCAL_RESULTS_DIR, args.csv)
    pd.DataFrame([row]).to_csv(
        csv_path,
        mode="a",
        header=not os.path.exists(csv_path),
        index=False,
    )
    
    del any_model
    import gc
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_name",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--expert_name",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--antiexpert_name",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--dataset",
        choices=["mednli", "mtsample_specialty", "clip", "fall_event_extraction"],
        type=str,
    )
    parser.add_argument(
        "--is_proxy",
        action="store_true",
    )
    parser.add_argument(
        "--is_unite",
        action="store_true"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        required=True
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        required=True
    )
    parser.add_argument(
        "--return_logits_for_analysis",
        action="store_true"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0
    )
    parser.add_argument(
        "--k",
        type=int,
        default=20
    )
    parser.add_argument(
        "--score_type",
        choices=["logits", "logprobs"],
        type=str
    )
    parser.add_argument(
        "--test_sft",
        action="store_true"
        
    )
    parser.add_argument(
        "--load_in_4bit", 
        action="store_true"
    )
    parser.add_argument(
        "--percent", 
        type=str, 
    )
    parser.add_argument(
        "--dataset_multi_label", 
        action="store_true"
    )
    parser.add_argument(
        "--constrained_decoding", 
        action="store_true"
    )
    parser.add_argument(
        "--csv", 
        type=str,   
        default="metrics.csv"
    )
    args = parser.parse_args()
    main(args)

