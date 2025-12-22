"""
Code that loads the dataset for training.
partially taken from https://github.com/autonomousvision/carla_garage/blob/main/team_code/data.py
(MIT licence)
"""

import os
import ujson
import numpy as np
import random
import cv2
import gzip
import sys
import pickle
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
# sys.path.append('/home/yli6sgh/projects/simlingo_vlx')
import torch
from simlingo_training.utils.custom_types import DeltaDatasetOutput
from simlingo_training.dataloader.dataset_base import BaseDataset
from simlingo_training.dataloader.language_utils import extract_simple_json_answer, perfect_answer, prompt_example


VIZ_DATA = False

class Data_Dreamer(BaseDataset):  # pylint: disable=locally-disabled, invalid-name
    """
    Custom dataset that dynamically loads a CARLA dataset from disk.
    """

    def __init__(self,
            **cfg,
        ):
        super().__init__(dreamer=True, **cfg)

    def __getitem__(self, index):
        """Returns the item at index idx. """
        # Disable threading because the data loader will already split in threads.
        cv2.setNumThreads(0)

        data = {}
        images = self.images[index]
        measurements = self.measurements[index]
        sample_start = self.sample_start[index]
        augment_exists = self.augment_exists[index]
        alternative_trajectories = self.alternative_trajectories[index]

        ######################################################
        ######## load current and future measurements ########
        ######################################################
        loaded_measurements, current_measurement, measurement_file_current = self.load_current_and_future_measurements(
            measurements,
            sample_start
            )
        
        data['measurement_path'] = measurement_file_current

        augment_sample = False
        aug_rotation = 0.0
        aug_translation = 0.0

        ######################################################
        ################## load waypoints ####################
        ######################################################
        data = self.load_waypoints(data, loaded_measurements, aug_translation, aug_rotation)
       
        speed_rounded = round(current_measurement['speed'], 1)
        data['speed'] = current_measurement['speed']

        data = self.load_route(data, current_measurement, aug_translation, aug_rotation)

        target_point = np.array(current_measurement['target_point'])
        target_point = self.augment_target_point(target_point, y_augmentation=aug_translation, yaw_augmentation=aug_rotation)
        next_target_point = np.array(current_measurement['target_point_next'])
        next_target_point = self.augment_target_point(next_target_point, y_augmentation=aug_translation, yaw_augmentation=aug_rotation)

        ######################################################
        ################## get alternatives ##################
        ######################################################
        alternative_file = str(alternative_trajectories, encoding='utf-8')
        alternative_file = alternative_file.replace('dreamer', 'dreamer_reason_json')
        with gzip.open(alternative_file, 'rt') as f1:
            alternative_trajectories = ujson.load(f1)

        options = []
        for key, option in alternative_trajectories.items():
            if 'factor' in key:
                continue
            for sample in option:
                if 'self_gen' not in sample['info']:
                    continue
                if sample['info']['self_gen'] is None:
                    continue
                options.append(sample)

        if len(options) == 0:
            rough_waypoints = data['waypoints_org']
            rough_route = data['route_adjusted_org']
            delta_prompt = f"<wpt> {'<ORG_WAYPOINTS>'*20} </wpt> <swpt> {'<ORG_SPEEDWAYPOINTS>'*10} </swpt>\n Please analyze previously generated waypoints following the example format and then refine the waypoints"
            # delta_prompt = f"Please analyze and refine the following waypoints: {'<ORG_WAYPOINTS>'*20 + '<ORG_SPEEDWAYPOINTS>'*10}"
            delta_prompt = delta_prompt + f". {prompt_example}"
            delta_answer = perfect_answer.replace('<SPEED>', str(speed_rounded)) + " Refined Waypoints:"

        else:
            chosen_option = random.choice(options) # 5 target_speed + (stop) + faster + slower + x lane_change + x crash

            # rough_route = chosen_option['route']
            # rough_waypoints = chosen_option['waypoints']
            generated_analysis_data = chosen_option['info']['self_gen']
            try:
                generated_answer, rough_waypoints, rough_route, zero_shot_example = extract_simple_json_answer(generated_analysis_data)
            except:
                print(generated_analysis_data)
            delta_prompt = f"<wpt> {'<ORG_WAYPOINTS>'*20} </wpt> <swpt> {'<ORG_SPEEDWAYPOINTS>'*10} </swpt>\n Please analyze previously generated waypoints following the example format and then refine the waypoints"
            delta_prompt = delta_prompt + f". {zero_shot_example}"
            delta_answer = generated_answer + " Refined Waypoints:"
        
        ######################################################
        ######## load navigational_conditioning ########
        ######################################################
        target_options, placeholder_values = self.get_navigational_conditioning( data, current_measurement, target_point, next_target_point)
            
        #answer = ''

        # if random.random() < 0.8:
        #     prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} {chosen_option['dreamer_instruction']}"
        # else:
        #     prompt = f"Current speed: {speed_rounded} m/s. {chosen_option['dreamer_instruction']}"
        # prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} {chosen_option['dreamer_instruction']}"
        prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} Predict the waypoints."
        answer = f"Waypoints:"#dreamer_answer

        answer = answer.replace('..', '.')
        prompt = prompt.replace('..', '.')

        #prompt = prompt.replace('..', '.').replace('  ', ' ').replace('!.', '!').replace('?.', '?')
        
        ######################################################
        ######## load current and past images ########
        ######################################################
        data = self.load_images(data, images, augment_sample=augment_sample)
        

        conversation_answer = [
            {
            "role": "assistant",
            "content": [
                {"type": "text", "text": f"{answer}"},
                ],
            },
        ]
        conversation_all = [
            {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{prompt}"},
                {"type": "image"},
                ],
            },
            {
            "role": "assistant",
            "content": [
                {"type": "text", "text": f"{answer}"},
                ],
            }
        ]
        delta_conversation_all = [
            {
            "role": "user",
            "content": [
                    {"type": "text", "text": delta_prompt},
                    ],
            },
            {
            "role": "assistant",
            "content": [
                    {"type": "text", "text": delta_answer},
                    ],
            },
        ]
        
        images = [data['rgb']]

        data_new = DeltaDatasetOutput(
            conversation = conversation_all,
            delta_conversation=delta_conversation_all,
            answer = conversation_answer,
            image_ff = data['rgb'],
            image_ff_org_size=data['rgb_org_size'],
            rough_waypoints = np.array(rough_waypoints),
            rough_path = np.array(rough_route),
            waypoints = data['waypoints_org'],
            waypoints_1d = data["waypoints_1d"],
            path = data['route_adjusted_org'], # no aug
            target_points = data['target_points'],
            speed = data['speed'],
            placeholder_values = placeholder_values,
            dataset = 'driving', # ?? dreamer
            measurement_path=data['measurement_path']
        )
        
        if VIZ_DATA:
            # front image with path and waypoints and commentary
            self.visualise_cameras(data_new, None, path, waypoints, options, name="dreamer_", prompt=prompt, answer=answer)
        return data_new

    def check_sample_lightweight(self, index):
        """
        Lightweight check for a single sample, skipping time-consuming operations like image loading.
        Check if the alternative_trajectories file exists and has valid options.
        Also verify if extract_simple_json_answer can work normally.
        
        Returns:
            (is_valid, alternative_file): is_valid is True if there are valid options and extract_simple_json_answer can be called, alternative_file is the file path
        """
        try:
            alternative_trajectories = self.alternative_trajectories[index]
            alternative_file = str(alternative_trajectories, encoding='utf-8')
            alternative_file = alternative_file.replace('dreamer', 'dreamer_reason_json')
            
            if not os.path.exists(alternative_file):
                return False, alternative_file
            
            with gzip.open(alternative_file, 'rt') as f1:
                alternative_trajectories = ujson.load(f1)
            
            options = []
            for key, option in alternative_trajectories.items():
                if 'factor' in key:
                    continue
                for sample in option:
                    if 'self_gen' not in sample['info']:
                        continue
                    if sample['info']['self_gen'] is None:
                        continue
                    options.append(sample)
            
            if len(options) == 0:
                return False, alternative_file
            
            chosen_option = random.choice(options)
            generated_analysis_data = chosen_option['info']['self_gen']
            
            try:
                generated_answer, rough_waypoints, rough_route, zero_shot_example = extract_simple_json_answer(generated_analysis_data)
                return True, alternative_file
            except Exception as e:
                return False, alternative_file
        except Exception as e:
            try:
                alternative_trajectories = self.alternative_trajectories[index]
                alternative_file = str(alternative_trajectories, encoding='utf-8')
                alternative_file = alternative_file.replace('dreamer', 'dreamer_reason_json')
            except:
                alternative_file = f"index_{index}"
            return False, alternative_file


def check_file_lightweight(alternative_file):
    """
    Lightweight check for a single file, used for multi-processing.
    Does not depend on the dataset object, only checks the file itself.
    
    Args:
        alternative_file: file path (string)
    
    Returns:
        (is_valid, alternative_file): is_valid is True if there are valid options and extract_simple_json_answer can be called
    """
    option_freq = defaultdict(int)
    try:
        if not os.path.exists(alternative_file):
            return False, alternative_file
        
        with gzip.open(alternative_file, 'rt') as f1:
            alternative_trajectories = ujson.load(f1)
        
        options = []
        
        for key, option in alternative_trajectories.items():
            if 'factor' in key:
                continue
            for sample in option:
                if 'self_gen' not in sample['info']:
                    continue
                if sample['info']['self_gen'] is None:
                    continue
                options.append(sample)
                option_freq[key] += 1
        
        if len(options) == 0:
            return False, alternative_file, option_freq
        
        
        chosen_option = random.choice(options)
        generated_analysis_data = chosen_option['info']['self_gen']
        
        try:
            generated_answer, rough_waypoints, rough_route, zero_shot_example = extract_simple_json_answer(generated_analysis_data)
            return True, alternative_file, option_freq
        except Exception as e:
            return False, alternative_file, option_freq
        
    except Exception as e:
        return False, alternative_file, option_freq


if __name__ == "__main__":
    from hydra import compose, initialize
    from hydra.core.global_hydra import GlobalHydra
    from simlingo_training.config import TrainConfig
    from tqdm import tqdm
    
    # seed all
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    def merge_dict(dict1, dict2):
        all_keys = set(dict1.keys()) | set(dict2.keys())
        merged = {k: dict1.get(k, 0) + dict2.get(k, 0) for k in all_keys}
        return merged
    
    # Clear any existing Hydra instance
    GlobalHydra.instance().clear()
    
    # Initialize Hydra with context manager to ensure proper cleanup
    with initialize(config_path="../config", version_base="1.1"):
        cfg = compose(config_name="config")
        
        cfg.data_module.base_dataset.use_commentary = True
        cfg.data_module.base_dataset.use_qa = True
        cfg.data_module.base_dataset.img_shift_augmentation = False

        print('Test Dataset')
        dataset = Data_Dreamer(                        
                            split="train",
                            bucket_name='all',
                            **cfg.data_module,
                            **cfg.data_module.base_dataset,
        )

        import time
        start = time.time()
        print(f"Dataset length: {len(dataset)}")
        
        use_fast_check = False  # 设置为 False 检查10000条样本
        
        if use_fast_check:
            print("Using fast check mode (skipping image loading)...")
            wrong_files = []
            total_option_freq = defaultdict(int)
            
            print("Collecting file paths...")
            file_paths = []
            for i in tqdm(range(len(dataset)), desc="Collecting paths"):
                try:
                    alternative_trajectories = dataset.alternative_trajectories[i]
                    alternative_file = str(alternative_trajectories, encoding='utf-8')
                    alternative_file = alternative_file.replace('dreamer', 'dreamer_reason_json')
                    file_paths.append(alternative_file)
                except Exception as e:
                    file_paths.append(f"index_{i}_error")
            
            # 使用多进程并行检查文件
            num_workers = min(multiprocessing.cpu_count(), 32)  
            print(f"Using {num_workers} processes for parallel checking")
            
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                future_to_index = {executor.submit(check_file_lightweight, file_path): i 
                                  for i, file_path in enumerate(file_paths)}
                
                with tqdm(total=len(file_paths), desc="Checking samples") as pbar:
                    for future in as_completed(future_to_index):
                        index = future_to_index[future]
                        try:
                            is_valid, alternative_file, option_freq = future.result()
                            total_option_freq = merge_dict(total_option_freq, option_freq)
                            if not is_valid:
                                wrong_files.append(alternative_file)
                        except Exception as e:
                            print(f"\nError checking sample {index}: {e}")
                            wrong_files.append(file_paths[index] if index < len(file_paths) else f"index_{index}_error")
                        pbar.update(1)
            
            dataset.wrong = wrong_files
            print(f"\nFound {len(wrong_files)} invalid samples")
            print(total_option_freq)
            import pdb
            pdb.set_trace()
        else:
            print("Using full check mode (loading all data including images)...")
            for i in tqdm(range(min(10000,len(dataset)))):
                data = dataset[i]
                import pdb
                pdb.set_trace()
                pass
        
        print(f"Time taken: {time.time() - start:.2f} seconds")        
        print("\n✓ Dataset validation successful!")

        # pickle_output_path = 'dreamer_delta_function_error_files.pkl'
        # with open(pickle_output_path, 'wb') as f:
        #     pickle.dump(dataset.wrong, f)
        # print(f"Saved {len(dataset.wrong)} error files to {pickle_output_path}")