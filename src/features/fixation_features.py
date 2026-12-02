import sys
from pathlib import Path
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)
import pandas as pd
import numpy as np

from configs import configs


def compute_fixation_spread(fixations, gaze_hits) : 
    fixation_centroids = []
    for fixation in fixations:
        indices = fixation['indices']
        positions = gaze_hits[indices]
        # compute center of each fixation
        centroid = np.mean(positions, axis=0)
        fixation_centroids.append(centroid)
    fixation_centroids = np.array(fixation_centroids)
    # computer overall center
    overall_centroid = np.mean(fixation_centroids, axis=0)
    # compute mean distance between each fixation center from overall center 
    mean_fixation_spread = np.mean(np.linalg.norm(fixation_centroids - overall_centroid, axis=1))
    std_fixation_spread = np.std(np.linalg.norm(fixation_centroids - overall_centroid, axis=1))

    return {
            "mean_fixation_spread": mean_fixation_spread,
            "std_fixation_spread": std_fixation_spread,
        }



def compute_fixation_spread_angle(fixations, gaze_directions):
    """
    Compute fixation spread in angular space (degrees),
    independent of scene geometry.

    Parameters:
    - fixations: list of dicts, each with 'indices'
    - gaze_directions: Nx3 array (already normalized or raw direction vectors)

    Returns:
    - mean_fixation_spread_deg
    - std_fixation_spread_deg
    - per_fixation_spread_deg (optional debug)
    """

    fixation_centroids = []

    # -----------------------------
    # 1. Compute fixation centroids in direction space
    # -----------------------------
    for fixation in fixations:
        idx = fixation["indices"]

        dirs = gaze_directions[idx]

        # safety normalization (important even if already unit vectors)
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        dirs = dirs / norms

        # centroid direction (mean direction)
        centroid = np.mean(dirs, axis=0)

        # re-normalize to unit vector (important step!)
        centroid_norm = np.linalg.norm(centroid)
        if centroid_norm > 0:
            centroid = centroid / centroid_norm

        fixation_centroids.append(centroid)

    fixation_centroids = np.array(fixation_centroids)

    # -----------------------------
    # 2. Overall gaze "center direction"
    # -----------------------------
    overall_centroid = np.mean(fixation_centroids, axis=0)
    overall_centroid = overall_centroid / (np.linalg.norm(overall_centroid) + 1e-8)

    # -----------------------------
    # 3. Angular distance (core part)
    # -----------------------------
    per_fixation_angles = []

    for c in fixation_centroids:
        dot = np.clip(np.dot(c, overall_centroid), -1.0, 1.0)
        angle = np.arccos(dot) * 180.0 / np.pi
        per_fixation_angles.append(angle)

    per_fixation_angles = np.array(per_fixation_angles)

    # -----------------------------
    # 4. Statistics
    # -----------------------------
    mean_fixation_spread_deg = np.mean(per_fixation_angles)
    std_fixation_spread_deg = np.std(per_fixation_angles)

    return {
        "mean_fixation_spread_deg": mean_fixation_spread_deg,
        "std_fixation_spread_deg": std_fixation_spread_deg,
        # "per_fixation_spread_deg": per_fixation_angles
    }



def check_frequency_condition(timestamps_window, freq_thresh):
    time_diffs = np.diff(timestamps_window)
    freqs = 1 / time_diffs
    return np.all(freqs >= freq_thresh)

def compute_head_relative_vectors(gaze_hit_window, gaze_origin_window):
    mean_origin = np.mean(gaze_origin_window, axis=0)
    vectors = gaze_hit_window - mean_origin
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms

def check_dispersion_condition(vectors_normalized, dispersion_thresh_deg):
    # compute angle between each pair of gaze direction vectors in the window 
    for m in range(len(vectors_normalized)):
        for n in range(m + 1, len(vectors_normalized)):
            # dot product of 2 normalized vectors = cos of angle between them --> dot product value between -1 , 1 
            # use np.clip to force the value to be between -1 , 1 (solve the floating-point errors)
            dot = np.clip(np.dot(vectors_normalized[m], vectors_normalized[n]), -1.0, 1.0)
            angle = np.arccos(dot) * 180 / np.pi
            if angle >= dispersion_thresh_deg:
                return False
    return True

def new_fixation(timestamps , window_indices) : 
    start_time = timestamps[window_indices[0]]
    end_time = timestamps[window_indices[-1]]
    return  {
        "start_time" :  start_time,
        "end_time" : end_time ,
        "duration" : end_time - start_time , 
        "indices" : window_indices
    }

    
def idt_fixation_detection(
    gaze_hit: np.ndarray,
    gaze_origin: np.ndarray,
    timestamps: np.ndarray,
    dispersion_thresh_deg=configs.FIXATION_DISPERSION_THRESHOLD,
    min_duration_s=configs.FIXATION_MIN_DURATION,
    freq_thresh_hz=configs.FIXATION_FREQUENCY_THRESHOLD
):
    """
    Adapted I-DT for VR with head-relative vectors.
    
    gaze_hit: N x 3 array of gaze hit positions in world space.
    gaze_origin: N x 3 array of gaze origin (head) positions in world space.
    timestamps: N array of timestamps in seconds.
    
    Returns: list of dict(start_time, end_time, duration, indices)
    """

    fixations = []
    n = len(timestamps)
    i = 0
    
    while i < n - 1:
        # minimum duration check : Initialize window to satisfy minimum duration
        j = i + 1
        while j < n and (timestamps[j] - timestamps[i]) < min_duration_s:
            j += 1
        
        if j >= n:
            break  # can't form a window of enough duration

        window_indices = list(range(i, j + 1)) # window that satisfy duration condition
        while True: 
            if not check_frequency_condition(timestamps[window_indices] , freq_thresh_hz):
                # Bad window (frequency condition not met)-> move start forward
                i += 1
                break
            # get unit gaze direction vectors with respect to mean head position within the window 
            # d = (g - h) / || g - h ||   , g--> gaze hit vector  , h --> mean head position vector    ,  d --> normalized direction vector 
            vectors_normalized = compute_head_relative_vectors(gaze_hit[window_indices] , gaze_origin[window_indices])
            if not check_dispersion_condition(vectors_normalized , dispersion_thresh_deg) :
                # Bad window (dispersion condition not met)-> move start forward
                i += 1
                break
                
            # fixation window is found with all conditions are met (dispersion , duration and sampling conditions) 
            # Either add this fixation window or expand it first then add it
            while True : # window expanding loop
                if j + 1 < n : # we can expand 
                    j += 1 
                    window_indices.append(j)
                    if not check_frequency_condition(timestamps[window_indices] , freq_thresh_hz) :
                        # can't expand further -> accept as fixation
                        fixations.append(new_fixation(timestamps , window_indices[:-1])) # use -1 to exclude the last added j 
                        i = window_indices[-1] 
                        break

                    vectors_normalized = compute_head_relative_vectors(gaze_hit[window_indices] , gaze_origin[window_indices])
                    if not check_dispersion_condition(vectors_normalized , dispersion_thresh_deg) or j + 1 >= n:
                        # can't expand further -> accept as fixation
                        fixations.append(new_fixation(timestamps , window_indices[:-1])) # use -1 to exclude the last added j 
                        i = window_indices[-1] 
                        break
                            
                else : # if j + 1 >= n  --> reached last point in time series  
                    # can't expand further -> accept as fixation
                    fixations.append(new_fixation(timestamps , window_indices))
                    i = window_indices[-1] 
                    break
            
            if j + 1 >= n :
                break
                    
    return fixations


def extract_fixation_features(df_level):
    time = df_level['time'].astype(float).values
    is_blinking = df_level[['isLeftEyeBlinking', 'isRightEyeBlinking']].any(axis=1)
    # exclude blinking records 
    df_clean = df_level[~is_blinking].copy()

    gaze_hits = df_clean[['gaze_hit_x', 'gaze_hit_y', 'gaze_hit_z']].astype(float).values
    gaze_origin = df_clean[['gazeOrigin_x', 'gazeOrigin_y', 'gazeOrigin_z']].astype(float).values
    gaze_directions =  df_clean[['gazeDirection_x', 'gazeDirection_y', 'gazeDirection_z']].astype(float).values
    timestamps = df_clean['time'].astype(float).values

    fixations = idt_fixation_detection(
        gaze_hits, gaze_origin, timestamps,
        dispersion_thresh_deg=configs.FIXATION_DISPERSION_THRESHOLD,
        min_duration_s=configs.FIXATION_MIN_DURATION,
        freq_thresh_hz=configs.FIXATION_FREQUENCY_THRESHOLD  )

    if not fixations:
        return fixations , {
            'has_fixation' : 0,
            'num_fixations': 0,
            'total_fixation_duration': 0,
            'fixation_rate': 0,
            'proportion_fixating': 0,

            'avg_fixation_duration': np.nan,
            'std_fixation_duration': np.nan,
            'max_fixation_duration': np.nan,
            'min_fixation_duration': np.nan,

            'mean_fixation_spread': np.nan ,
            'std_fixation_spread' : np.nan , 

            'mean_fixation_spread_deg' :np.nan , 
            'std_fixation_spread_deg' : np.nan , 
            
              }

    durations = [fix['duration'] for fix in fixations]
    # total_trial_time = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 1.0
    total_trial_time = time[-1] - time[0] if len(time) > 1 else 1.0

    # Rate and proportion
    fixation_rate = len(fixations) / total_trial_time
    # What fraction of the total trial time the user spent fixating
    proportion_fixating = np.sum(durations) / total_trial_time

    fixation_features = {
        'has_fixation' : 1,
        'num_fixations': len(fixations),
        'total_fixation_duration': np.sum(durations),
        'fixation_rate': fixation_rate,
        'proportion_fixating': proportion_fixating,

        'avg_fixation_duration': np.mean(durations),
        'std_fixation_duration': np.std(durations),
        'max_fixation_duration': np.max(durations),
        'min_fixation_duration': np.min(durations),
    }

    spatial_fixation_spread_features = compute_fixation_spread(fixations,gaze_hits,)
    angular_fixation_spread_features = compute_fixation_spread_angle(fixations, gaze_directions )

    fixation_features.update(spatial_fixation_spread_features)
    fixation_features.update(angular_fixation_spread_features)


    return fixations , fixation_features


