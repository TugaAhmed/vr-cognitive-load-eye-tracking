import os
import sys
from pathlib import Path
project_path = str(Path().resolve().parents[0])
sys.path.append(project_path)

from configs.configs import (
    RANDOM_SEED,
    FEATURES,
    MODEL_CONFIGS,
    RESULTS_PATH,
    
)

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import random
import numpy as np
import torch


from prepare_data import prepare_data
from data_loader import make_loader
from models.build_model import build_model
from train import train_model
from evaluate import evaluate_model, plot_training_history, plot_test_results


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(True)



# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------
MODEL_NAME = "alstm_fcn"  


def main():

    set_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Model:", MODEL_NAME)

    # --------------------------------------------------
    # 1. Output directories
    # --------------------------------------------------

    output_dir = RESULTS_PATH / MODEL_NAME

    checkpoint_dir = output_dir / "checkpoints"
    plot_dir = output_dir / "plots"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. Prepare data
    # --------------------------------------------------
    print("Preparing data...")
    train_set, val_set, test_set = prepare_data()

    print("Training trials:", len(train_set["y"]))
    print("Validation trials:", len(val_set["y"]))
    print("Testing trials:", len(test_set["y"]))

    # --------------------------------------------------
    # 3. Create DataLoaders
    # --------------------------------------------------

    print("Creating DataLoaders...")
    train_loader = make_loader(
        train_set,
        shuffle=True,
        device=device,
        seed=RANDOM_SEED,
    )

    val_loader = make_loader(
        val_set,
        shuffle=False,
        device=device,
    )

    test_loader = make_loader(
        test_set,
        shuffle=False,
        device=device,
    )
    
    X_batch, lengths_batch, y_batch = next(iter(train_loader))


    # --------------------------------------------------
    # 4. Build model
    # --------------------------------------------------

    print("Building model...")
    model_config = MODEL_CONFIGS[MODEL_NAME]

    model = build_model(
        MODEL_NAME,
        model_config,
    ).to(device)

    print(model)

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    # --------------------------------------------------
    # 5. Train
    # --------------------------------------------------
    print("Training model...")
    history_df = train_model(
        model=model,
        model_name=MODEL_NAME,
        model_config=model_config,
        train_loader=train_loader,
        val_loader=val_loader,
        train_set=train_set,
        device=device,
        output_dir=output_dir,
        features=FEATURES,
        seed=RANDOM_SEED,
    )

    # --------------------------------------------------
    # 6. Training plots
    # --------------------------------------------------
    print("Plotting training history...")
    plot_training_history(
        history_df,
        MODEL_NAME,
        plot_dir,
    )

    # --------------------------------------------------
    # 7. Test selected checkpoint
    # --------------------------------------------------
    print("Testing selected checkpoint...")
    selected_checkpoint = (
        checkpoint_dir / "best_model_f1_class0.pt"
    )

    results = evaluate_model(
        checkpoint_path=selected_checkpoint,
        test_loader=test_loader,
        test_set=test_set,
        device=device,
        output_dir=output_dir,
    )

    # --------------------------------------------------
    # 8. Test plots
    # --------------------------------------------------
    print("Plotting test results...")
    plot_test_results(
        results,
        MODEL_NAME,
        plot_dir,
    )

    print("\nExperiment completed!")
    print("Results saved in:", output_dir)


if __name__ == "__main__":
    main()