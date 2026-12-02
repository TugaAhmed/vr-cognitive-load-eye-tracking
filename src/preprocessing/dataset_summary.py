from pathlib import Path
import sys
import pandas as pd
import json

# add project path
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)

from configs import configs

def summarize_interpolated_data():
    report = {}

    for task in configs.TASKS:
        task_dir = configs.INTERPOLATED_DATA_PATH / task

        if not task_dir.exists():
            continue

        print(f"\n==================== {task.upper()} ====================")

        task_summary = {
            "total_participants": 0,
            "total_levels": 0,
            "participants": {}
        }

        total_levels_count = 0  # ✅ FIX

        # -------------------------
        # Loop participants
        # -------------------------
        for participant_folder in sorted(task_dir.iterdir()):

            if not participant_folder.is_dir():
                continue

            pid = participant_folder.name

            gaze_path = participant_folder / f"gaze_interpolated{pid}.pkl"
            levels_path = participant_folder / f"levels_interpolated{pid}.pkl"

            if not gaze_path.exists() or not levels_path.exists():
                continue

            gaze = pd.read_pickle(gaze_path)
            levels = pd.read_pickle(levels_path)

            if "level" not in levels.columns:
                continue

            participant_levels = sorted(levels["level"].unique().tolist())
            num_levels = len(participant_levels)

            # store participant
            task_summary["participants"][pid] = {
                "num_levels": num_levels,
                "levels": participant_levels
            }

            task_summary["total_participants"] += 1
            total_levels_count += num_levels   # ✅ FIX

        # -------------------------
        # Final stats
        # -------------------------
        task_summary["total_levels"] = total_levels_count  # ✅ FIX

        report[task] = task_summary

        # print
        print(f"Total participants: {task_summary['total_participants']}")
        print(f"Total levels (sum across participants): {task_summary['total_levels']}")

        for pid, pdata in task_summary["participants"].items():
            print(f"  p{pid} --> {pdata['num_levels']} levels: {pdata['levels']}")

    # save
    save_path = configs.TRIALS_REPORTS_PATH / "interpolated_summary.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\n✅ Report saved to: {save_path}")

    return report


if __name__ == "__main__":
    summarize_interpolated_data()