from pathlib import Path
import sys
import pandas as pd

# add project path
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)

from configs import configs


def fix_levels_file(pid=18, task="restorer"):
    # -------------------------
    # Locate file
    # -------------------------
    levels_path = configs.RAW_DATA_PATH / task / str(pid) / f"level_events{pid}.pkl"
    levels_path_clean = configs.RAW_DATA_PATH / task / str(pid) / f"level_events_clean{pid}.pkl"

    if not levels_path.exists():
        print("❌ Levels file not found:", levels_path)
        return

    # -------------------------
    # Load
    # -------------------------
    levels = pd.read_pickle(levels_path)

    print("Before cleaning:")
    print("Rows:", len(levels))
    print("Unique levels:", levels["Level"].nunique())

    # -------------------------
    # Detect duplicates
    # -------------------------
    counts = levels["Level"].value_counts()
    duplicates = counts[counts > 1]

    if duplicates.empty:
        print("✅ No duplicated levels found")
        return

    print("\n⚠️ Duplicated levels detected:")
    print(duplicates)

    for lvl in duplicates.index:
        print(f"\nLevel {lvl} rows:")
        print(levels[levels["Level"] == lvl])

    # -------------------------
    # FIX STRATEGY
    # -------------------------
    # Option 1 (recommended): keep row with max duration
    levels_clean = (
            levels.drop_duplicates(subset=["Level"], keep="first")
        )
   

    # -------------------------
    # Verify
    # -------------------------
    print("\nAfter cleaning:")
    print("Rows:", len(levels_clean))
    print("Unique levels:", levels_clean["Level"].nunique())

    assert levels_clean["Level"].is_unique, "❌ Still duplicates exist!"

    # -------------------------
    # Save (overwrite)
    # -------------------------
    levels_clean.to_pickle(levels_path_clean)

    print("\n✅ Cleaned file saved (overwritten):")
    print(levels_path_clean)


if __name__ == "__main__":
    fix_levels_file()