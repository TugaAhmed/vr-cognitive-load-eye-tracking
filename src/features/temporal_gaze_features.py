import sys
from pathlib import Path
project_path = str(Path().resolve().parents[1])
sys.path.append(project_path)
import pandas as pd
import numpy as np
from scipy.stats import entropy
from configs import configs
from src.utils.utils import compute_head_relative_vectors , compute_angular_velocity


def extract_trial_angular_velocity_features(df_clean):
    gaze_hits = df_clean[['gaze_hit_x', 'gaze_hit_y', 'gaze_hit_z']].values
    gaze_origins = df_clean[['gazeOrigin_x', 'gazeOrigin_y', 'gazeOrigin_z']].values
    timestamps = df_clean['time'].astype(float).values

    # all direction vectors during trial 
    vectors_norm = compute_head_relative_vectors(gaze_hits, gaze_origins)
    velocities = compute_angular_velocity(vectors_norm, timestamps)

    # Clean velocities
    valid_mask = np.isfinite(velocities)
    velocities = velocities[valid_mask]
    velocities = velocities[velocities < 1000]

    if len(velocities) == 0:
        return {
            'angular_velocity_mean': np.nan,
            'angular_velocity_std': np.nan,
            'angular_velocity_var': np.nan,}

    return {
        'angular_velocity_mean': np.mean(velocities),
        'angular_velocity_std': np.std(velocities),
        'angular_velocity_var': np.var(velocities),}


def extract_temporal_gaze_features(df_level):
    """
    Extract temporal dynamics and gaze features for cognitive load analysis.
    df_level: DataFrame with gaze data for one level.
    """

    features = {}
    # 1. Remove blinks
    is_blinking = df_level[['isLeftEyeBlinking', 'isRightEyeBlinking']].any(axis=1)
  
    df_clean = df_level[~is_blinking].copy()
    timestamps = df_clean['time'].astype(float).values
    total_trial_time = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 1.0
    
    if df_clean.empty or len(df_clean) < 2:
        # No usable data
        features.update({
            'num_object_transitions': 0,
            'gaze_origin_range_x': 0,
            'gaze_origin_range_y': 0,
            'gaze_origin_range_z': 0,

            'std_gaze_origin_x': 0,
            'std_gaze_origin_y': 0,
            'std_gaze_origin_z': 0,

            'std_gaze_direction_x': 0,
            'std_gaze_direction_y': 0,
            'std_gaze_direction_z': 0,

            'angular_velocity_mean': 0,
            'angular_velocity_std': 0,
            'angular_velocity_var': 0,  })

        return features

    trial_angular_velocity_features = extract_trial_angular_velocity_features(df_clean)
    
    # 2. Gaze origin and direction vectors
    gaze_origins = df_clean[['gazeOrigin_x', 'gazeOrigin_y', 'gazeOrigin_z']].values
    gaze_directions = df_clean[['gazeDirection_x', 'gazeDirection_y', 'gazeDirection_z']].values 		
 
    # 3. Gaze hit object transitions over time
    obj_names = df_clean['object_name'].values
    # How many times did the object change between consecutive time steps
    num_transitions = np.sum(obj_names[1:] != obj_names[:-1])
    features['num_object_transitions'] = num_transitions
    features['object_transitions_rate'] = num_transitions / total_trial_time

    # 4. Gaze origin range (max - min) --> How much the head position moved in space.
    origin_range = gaze_origins.max(axis=0) - gaze_origins.min(axis=0)
    features['gaze_origin_range_x'] = origin_range[0]
    features['gaze_origin_range_y'] = origin_range[1]
    features['gaze_origin_range_z'] = origin_range[2]

    # 5. Mean and std of gaze origin
    # origin_mean = gaze_origins.mean(axis=0)
    origin_std = gaze_origins.std(axis=0)
    
    features['std_gaze_origin_x'] = origin_std[0]
    features['std_gaze_origin_y'] = origin_std[1]
    features['std_gaze_origin_z'] = origin_std[2]

    # 6. Mean and std of gaze direction
    # dir_mean = gaze_directions.mean(axis=0)
    
    features['std_gaze_direction_x'] = dir_std[0]
    features['std_gaze_direction_y'] = dir_std[1]
    features['std_gaze_direction_z'] = dir_std[2]

    features.update(trial_angular_velocity_features)

   
    return features
