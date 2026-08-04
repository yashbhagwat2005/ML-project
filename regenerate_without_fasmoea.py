import os
import pickle
import sys

from compare_models import _build_tables
from plot_results import generate_all_figures

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

def process_dataset(dataset):
    print(f"Processing {dataset}...")
    out_dir = os.path.join(RESULTS_DIR, dataset)
    pkl_path = os.path.join(out_dir, f"topn_results_{dataset}.pkl")
    
    if not os.path.exists(pkl_path):
        print(f"Pickle not found: {pkl_path}")
        return
        
    with open(pkl_path, "rb") as f:
        all_topn_results = pickle.load(f)
        
    # Remove FAS-MOEA keys
    keys_to_remove = ["FAS-MOEA (Item-CF)", "FAS-MOEA (User-CF)"]
    for k in keys_to_remove:
        if k in all_topn_results:
            print(f"Removing {k}")
            del all_topn_results[k]
            
    # Regenerate tables
    print("Building tables...")
    _build_tables(all_topn_results, dataset, out_dir=out_dir)
    
    # Regenerate figures
    print("Building figures...")
    generate_all_figures(dataset, all_topn_results, out_dir=out_dir)
    
if __name__ == "__main__":
    process_dataset("ml-100k")
    process_dataset("ml-1m")
    print("Done.")
