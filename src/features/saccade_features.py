import sys
from pathlib import Path
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)
import pandas as pd
import numpy as np
from scipy.stats import entropy
from configs import configs
from src.utils.utils import compute_head_relative_vectors , compute_angular_velocity



def detect_saccades(
    gap_data,
    gap_vectors_norm,
    timestamps,
    min_velocity=50.0,        # degrees/sec threshold
    max_velocity = 800 , 
    min_duration=0.020,          # 20 ms minimum saccade duration
    max_duration=0.100,          # 100 ms max saccade duration
    max_delta_t=0.050,           # max allowed time between samples
    
):
    """
    Detect saccades using combined labeling + sliding window refinement.
    
    Returns list of dicts, each with:
        start_time, end_time, duration, indices, gaze_vectors, velocities
    """

    # list of all angular velocities computed between each consecutive gaze directions
    velocities = compute_angular_velocity(gap_vectors_norm, timestamps)
    n = len(velocities)

    saccades = []
    i = 0
    while i < n:
        if velocities[i] < min_velocity or velocities[i] > max_velocity:
            # not saccade --> forward start
            i += 1
            continue
        
        # Find candidates consecutive velocities that satisfy thresholds
        v_start = i
        v_end = i
        while v_end < n: # expanding loop
            if velocities[v_end] < min_velocity or velocities[v_end] > max_velocity:
                # stop expanding -> velocity condition not met
                break
            # Check delta time between timestamps is not too large
            if (v_end + 1 < len(timestamps)) and (timestamps[v_end + 1] - timestamps[v_end] > max_delta_t):
                # stop expanding -> delta_t condition not met
                break
            v_end += 1

        start_idx = v_start
        end_idx = v_end

        # if end_idx >= len(timestamps):
        #     end_idx = len(timestamps) - 1

        saccade_duration = timestamps[end_idx] - timestamps[start_idx]
        if min_duration <= saccade_duration <= max_duration and (end_idx - start_idx) >= 1:
            # saacade is found --> (1) gab between consecutive points is checked  
            # (2) angular velocity between consecutive points is checked  (3) duration is checked
            gaze_indices = list(range(start_idx, end_idx + 1))
            saccade_gaze_points = gap_data[start_idx:end_idx + 1]
            saccade_velocities = velocities[start_idx:end_idx]  # note: velocities are 1 less than time_points

            
            start_vector = gap_vectors_norm[start_idx]
            end_vector = gap_vectors_norm[end_idx]
            
            # compute amplitude as sum of angles between consecutive steps 
            step_angles = np.arccos(
                np.clip(
                    np.sum(gap_vectors_norm[start_idx:end_idx] * gap_vectors_norm[start_idx+1:end_idx+1], axis=1), -1.0, 1.0 ) ) * 180 / np.pi

            amplitude = np.sum(step_angles)

            # Compute direction (unit vector show the direction the eye moved )
            direction_vector = end_vector - start_vector
            direction_norm = np.linalg.norm(direction_vector)
            if direction_norm > 0:
                direction = direction_vector / direction_norm
            else:
                direction = np.zeros_like(direction_vector)

            # Compute speed (deg/sec)
            
            speed = amplitude / saccade_duration if saccade_duration > 0 else 0
            peak_velocity = np.max(saccade_velocities)
            # -----------------------------

            saccades.append({
                'start_time': timestamps[start_idx],
                'end_time': timestamps[end_idx],
                'duration': saccade_duration,
                'indices': gaze_indices,
                'velocities': saccade_velocities,
                'peak_velocity': peak_velocity ,
                'amplitude': amplitude,
                'direction': direction,
                'speed': speed,
                'saccade_gaze_points': saccade_gaze_points,
            })
        # not saccade (duration condition not met) --> forward start 
        # or  prev saccade is done , start new saccade
        i = v_end + 1

    return saccades




def extract_saccade_features(df_level):
    """
    Extract saccade-related features (in all trail NOT between fixations).
    Uses head-relative vectors for angular velocity in VR.
    
    Parameters
    ----------
    df_level : pd.DataFrame
        Raw gaze data for this level.
    fixations : list of dict include (start_time, end_time, duration, indices)
        Detected fixations.
        
    Returns
    -------
    dict
        Summary saccade features for the level.
    """
    zero_saccade_features = {
        'has_saccade' : 0 , 
        'num_saccades': 0,
        'total_saccade_duration': 0,

        'avg_saccade_duration': np.nan,
        'std_saccade_duration': np.nan,
        'max_saccade_duration': np.nan,
        'min_saccade_duration': np.nan,
        
        'total_amplitude' : 0,
        'mean_amplitude': np.nan,
        'std_amplitude': np.nan,
        'max_amplitude': np.nan,
        'min_amplitude' : np.nan,
        'amplitude_rate' : 0 ,
        
        
        'mean_peak_velocity': np.nan,
        'std_peak_velocity': np.nan,
        'max_peak_velocity' : np.nan,
        'min_peak_velocity' : np.nan,

        'saccades_angular_velocity_mean' : np.nan , 
        'saccades_angular_velocity_std' :  np.nan , 
        'saccades_angular_velocity_var' :  np.nan ,  
        
        'mean_saccade_speed': np.nan,
        'std_saccade_speed': np.nan,
        'max_saccade_speed' : np.nan,
        'min_saccade_speed' : np.nan,
    
        'direction_entropy': np.nan,
        'amplitude_peak_velocity_corr': np.nan, 

        'saccade_rate' : 0 , 
        'saccade_duration_pct' : 0 , 
        
    }
    
    
    time = df_level['time'].astype(float).values
    is_blinking = df_level[['isLeftEyeBlinking', 'isRightEyeBlinking']].any(axis=1)
    df_clean = df_level[~is_blinking].copy()

    all_saccades = []    
    gaze_hits = df_clean[['gaze_hit_x', 'gaze_hit_y', 'gaze_hit_z']].values
    gaze_origins = df_clean[['gazeOrigin_x', 'gazeOrigin_y', 'gazeOrigin_z']].values
    timestamps = df_clean['time'].astype(float).values

    
    # get the normalized gaze direction vector relative to mean head position for each gaze point in th gab 
    vectors_norm = compute_head_relative_vectors(gaze_hits, gaze_origins)

    # return all saccades in this gap
    all_saccades = detect_saccades(
        df_clean,
        vectors_norm,
        timestamps=timestamps , 
        min_velocity= configs.SACCADE_MIN_VELOCITY_THRESHOLD,        
        max_velocity = configs.SACCADE_MAX_VELOCITY_THRESHOLD, 
        min_duration= configs.SACCADE_MIN_DURATION_THERSHOLD,    
        max_duration= configs.SACCADE_MAX_DURATION_THRESHOLD,    
        max_delta_t= configs.SACCADE_MAX_DELTA_T, 
    )
        
    # No saccades detected in any gap
    if not all_saccades:
        return [], zero_saccade_features

    durations = [s['duration'] for s in all_saccades]
    amplitudes = [s['amplitude'] for s in all_saccades]
    peak_velocities = [s['peak_velocity'] for s in all_saccades]
    speeds = [s['speed'] for s in all_saccades]
    directions = [s['direction'] for s in all_saccades]


    # round each direction vector to 1 decimal place so you have discrete categories then groups “similar directions” together
    direction_bins = [tuple(np.round(d, decimals=1)) for d in directions]
    
    # number of times each unique direction occurred.
    unique, counts = np.unique(direction_bins, axis=0, return_counts=True)

    # quantify how diverse the directions of saccades are using Shannon entropy
    direction_entropy = entropy(counts)

    # Pearson correlation coefficient between saccade amplitudes and peak velocities
    amplitude_peak_corr = np.corrcoef(amplitudes, peak_velocities)[0, 1] if len(amplitudes) > 1 else 0
    total_trial_time = time[-1] - time[0] if len(time) > 1 else 1.0

    # --- Angular velocity variance ---
    all_velocities = np.concatenate([s['velocities'] for s in all_saccades])
   

    
    return all_saccades , {
        'has_saccade' : 1 , 
        'num_saccades': len(all_saccades),
        'avg_saccade_duration': np.mean(durations),
        'std_saccade_duration': np.std(durations),
        'max_saccade_duration': np.max(durations),
        'min_saccade_duration': np.min(durations),
        'total_saccade_duration': np.sum(durations),
        
        'mean_amplitude': np.mean(amplitudes),
        'std_amplitude': np.std(amplitudes),
        'max_amplitude': np.max(amplitudes),
        'min_amplitude' : np.min(amplitudes),
        'total_amplitude' : np.sum(amplitudes),
        'amplitude_rate' : np.sum(amplitudes) / total_trial_time , 
        
        'mean_peak_velocity': np.mean(peak_velocities),
        'std_peak_velocity': np.std(peak_velocities),
        'max_peak_velocity' : np.max(peak_velocities),
        'min_peak_velocity' : np.min(peak_velocities),

        'saccades_angular_velocity_mean' : np.mean(all_velocities) , 
        'saccades_angular_velocity_std' : np.std(all_velocities) , 
        'saccades_angular_velocity_var' : np.var(all_velocities) , 
        
        'mean_saccade_speed': np.mean(speeds),
        'std_saccade_speed': np.std(speeds),
        'max_saccade_speed' : np.max(speeds),
        'min_saccade_speed' : np.min(speeds),
        
        'direction_entropy': direction_entropy,
        'amplitude_peak_velocity_corr': amplitude_peak_corr,

        'saccade_rate' : len(all_saccades) / total_trial_time , 
        'saccade_duration_pct' : np.sum(durations) / total_trial_time , 
        
    }
