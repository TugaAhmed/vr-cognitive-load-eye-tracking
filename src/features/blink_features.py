import sys
from pathlib import Path
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)
import pandas as pd
import numpy as np

from configs import configs

def merge_close_blinks(blocks, level_id  , max_gap=0.1 ):
    """
    Merge blink blocks separated by small gaps (<= max_gap seconds).
    """
    if not blocks:
        return []

    merged = []
    current = blocks[0].copy()

    for next_block in blocks[1:]:
        gap = next_block["start"] - current["end"]
        if gap <= max_gap:
            # Merge
            current["end"] = next_block["end"]
            current["duration"] = current["end"] - current["start"]
        else:
            merged.append(current)
            current = next_block.copy()

    merged.append(current)

    # Recompute validity after merging
    for b in merged:
        b["is_valid"] = (
            configs.BLINK_MIN_DURATION <= b["duration"] <= configs.BLINK_MAX_DURATION
        )

    return merged


def extract_blink_blocks(
    blink_series,
    time_series,
    level_id,
    min_duration=configs.BLINK_MIN_DURATION,
    max_duration=configs.BLINK_MAX_DURATION , 
    
):
    """
    Returns:
        List of dicts for each blink block:
        {
            'start': float,
            'end': float,
            'duration': float,
            'is_valid': bool
        }
    """

    blocks = []
    start = None

    for i in range(len(blink_series)):
        if blink_series[i] and start is None:
            if i > 0:
                # Blink started somewhere between the last false and first true 
                start = (time_series[i] + time_series[i-1]) / 2
            else:
                start = time_series[i]  # fallback for first sample

        elif not blink_series[i] and start is not None:
            # Blink ended somewhere between the last True and first False 
         
            end = (time_series[i] + time_series[i-1]) / 2
            duration = end - start
            is_valid = (min_duration <= duration <= max_duration)
            
            blocks.append({
                "start": start,
                "end": end,
                "duration": duration,
                "is_valid": is_valid
            })

            start = None

    # handle last block
    if start is not None:
        end = time_series[-1]
        duration = end - start
        is_valid = (min_duration <= duration <= max_duration)
        blocks.append({
            "start": start,
            "end": end,
            "duration": duration,
            "is_valid": is_valid
        })

    return blocks


def compute_ibi(valid_blocks):
    # extract time between blinks (inter-blink intervals)
    if len(valid_blocks) < 2:
        return {
            "ibi": [],
            "mean_ibi": np.nan,
            "std_ibi": np.nan,
            "ibi_cv": np.nan
        }
    blink_starts = np.array([b["start"] for b in valid_blocks])
    ibi = np.diff(blink_starts)
    return {
        "ibi": ibi,  # raw intervals (useful for debugging / later analysis)
        "mean_ibi": ibi.mean(),
        "std_ibi": ibi.std(),
        "ibi_cv": ibi.std() / ibi.mean() if ibi.mean() > 0 else np.nan
    }


def extract_blink_features(df_level):

    time = df_level['time'].values
    is_blinking = (
        df_level['isLeftEyeBlinking'] |
        df_level['isRightEyeBlinking']
    ).values

    level_id = df_level["level"].iloc[0]
    # extract blinks block from trial df
    blocks = extract_blink_blocks(blink_series = is_blinking,
        time_series = time , 
        level_id = level_id ,
        min_duration=configs.BLINK_MIN_DURATION,
        max_duration=configs.BLINK_MAX_DURATION , 
       )
    
    # merge close blink blocks (gap <= 100 ms )
    blocks = merge_close_blinks(blocks=blocks , level_id=level_id , max_gap=configs.BLINK_MERGE_GAP)
   
    

    valid_blocks = [b for b in blocks if b["is_valid"]]
    invalid_blocks = [b for b in blocks if not b["is_valid"]]
    long_blinks = [b for b in blocks if b["duration"] > configs.BLINK_MAX_DURATION]

    valid_durations = np.array([b["duration"] for b in valid_blocks])
    # invalid_durations = np.array([b["duration"] for b in invalid_blocks])

    trial_total_time = time[-1] - time[0] if len(time) > 1 else 0

    ibi_features = compute_ibi(valid_blocks)


    return {
        # -------- VALID BLINKS --------
        # "valid_blocks" : valid_blocks , 
        "has_blink" : 1 if len(valid_blocks) > 0 else 0 ,
        "blink_count": len(valid_blocks),
        "blink_rate": len(valid_blocks) / trial_total_time if trial_total_time > 0 else 0,
        "blink_time_ratio" : valid_durations.sum() / trial_total_time if trial_total_time > 0 else 0,
        "total_blink_duration": valid_durations.sum() if len(valid_durations) else 0,
        
        "mean_blink_duration": valid_durations.mean() if len(valid_durations) else np.nan, # use np.nan to discriminate between no blinking and frequent micro blinks
        "longest_blink_duration" : valid_durations.max() if len(valid_durations) else np.nan, 
        

        # -------- INVALID BLINKS --------
        # "invalid_blocks" : invalid_blocks , 
        "invalid_blink_count": len(invalid_blocks),
        "invalid_blink_ratio": len(invalid_blocks) / len(blocks) if len(blocks) else 0,

        # -------- LONG BLINKS (IMPORTANT FOR FATIGUE) --------
        "num_long_blinks": len(long_blinks),
        "long_blink_ratio": len(long_blinks) / len(blocks) if blocks else 0,
        "total_long_blink_time": sum(b["duration"] for b in long_blinks),

        # -------- TIMING --------
        "time_to_first_blink":
            (valid_blocks[0]["start"] - time[0]) if valid_blocks else np.nan,

        # -------- IBI FEATURES --------
        "mean_ibi": ibi_features["mean_ibi"],
        "std_ibi": ibi_features["std_ibi"],
        "ibi_cv": ibi_features["ibi_cv"],

     
   }