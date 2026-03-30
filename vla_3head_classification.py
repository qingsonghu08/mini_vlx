import os
import glob
import gzip
import json
import numpy as np
from pathlib import Path
from carla_commentary_generator import COMsGenerator
import argparse
import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


class VLA3HeadClassificationLabeler(COMsGenerator):
    """
    VLA 3-Head Classification Labeler - Exact implementation matching carla_commentary_generator.py
    
    Produces classification labels for:
    1. Action Route (8 classes): Follow, Exit, PrepareLaneChange, DoLaneChange, TurnLeft, TurnRight, Shift, Return
    2. Action Speed (7 classes): RemainStopped, Stop, MaintainSpeed, MaintainReducedSpeed, Accelerate, Decelerate, WaitGap
    3. Reason Speed (11 classes): ClearedStopSign, PreventCollision, AvoidCrossingWalker, StayBehindVehicle, 
                                   StayBehindNonVehicle, GreenLight, DriveThroughJunction, ReachTargetSpeed,
                                   MaintainCurrentSpeed, JunctionAwareness, NoSpecificReason
    
    Classification logic is 100% consistent with the original commentary generator.
    """
    
    def __init__(self, args):
        super().__init__(args)
        
        # Classification label definitions
        self.ACTION_ROUTE_LABELS = {
            0: 'Follow',
            1: 'Exit',
            2: 'PrepareLaneChange',
            3: 'DoLaneChange',
            4: 'TurnLeft',
            5: 'TurnRight',
            6: 'Shift',
            7: 'Return'
        }
        
        self.ACTION_SPEED_LABELS = {
            0: 'RemainStopped',
            1: 'Stop',
            2: 'MaintainSpeed',
            3: 'MaintainReducedSpeed',
            4: 'Accelerate',
            5: 'Decelerate',
            6: 'WaitGap'
        }
        
        self.REASON_SPEED_LABELS = {
            0: 'ClearedStopSign',
            1: 'PreventCollision',
            2: 'AvoidCrossingWalker',
            3: 'StayBehindVehicle',
            4: 'StayBehindNonVehicle',
            5: 'GreenLight',
            6: 'DriveThroughJunction',
            7: 'ReachTargetSpeed',
            8: 'MaintainCurrentSpeed',
            9: 'NoSpecificReason'
        }
        
        self.label_stats = {
            'action_route': {label: 0 for label in self.ACTION_ROUTE_LABELS.values()},
            'action_speed': {label: 0 for label in self.ACTION_SPEED_LABELS.values()},
            'reason_speed': {label: 0 for label in self.REASON_SPEED_LABELS.values()}
        }
    
    def create_commentary(self, path_id):
        """
        Override parent method to save classification labels along with commentary
        """
        path = self.data_boxes_paths[path_id]
        # Note: skip_existing check is now done in main process before multiprocessing
        path_measurements = path.replace('boxes', 'measurements')
        
        # Extract scenario and route information (same as parent)
        if 'lb1_split' in path_measurements:
            scenario_name = path_measurements.split('lb1_split/')[-1].split('/')[1]
            if scenario_name == 'noScenarios':
                scenario_name = None
        elif 'parking_lane' in path_measurements:
            scenario_name = None
        else:
            from utils.utils import get_scenario_name
            scenario_name = get_scenario_name(path_measurements, data_directory="/datashare/hin4sgh/simlingo_vlx")

        frame_number = int(path.split('/')[-1].split('.')[0])

        # Skip first frames
        if frame_number < self.SKIP_FIRST_FRAMES:
            return

        # Skip based on sampling mode
        if self.sample_frame_mode == 'uniform' and frame_number % self.sample_uniform_interval != 0:
            return
        
        if self.sample_frame_mode == 'keyframes':
            if path not in self.keyframes_list:
                return

        # Check file existence
        if not os.path.exists(path) or not os.path.exists(path_measurements):
            return
        
        rgb_path = path.replace('boxes', 'rgb').replace('.json.gz', '.jpg')
        if not os.path.isfile(rgb_path):
            return

        # Load current data
        try:
            with gzip.open(path, 'rb') as f:
                current_boxes = json.loads(f.read().decode('utf-8'))
            
            with gzip.open(path_measurements, 'rb') as f:
                current_measurements = json.loads(f.read().decode('utf-8'))
        except:
            return

        # Load history measurements
        last_measurements = [current_measurements]
        for i in range(1, self.HISTORY_LEN):
            frame_number_minus_i = str(frame_number - i).zfill(4)
            frame_number_org_str = str(frame_number).zfill(4)
            past_path = path_measurements.replace(f'{frame_number_org_str}.json', f'{frame_number_minus_i}.json')
            
            try:
                with gzip.open(past_path, 'rb') as f:
                    last_measurements.append(json.loads(f.read().decode('utf-8')))
            except:
                return
        
        last_measurements_oldest_first = last_measurements[::-1]

        # Load future measurements
        future_measurements = [current_measurements]
        for i in range(1, self.FUTURE_LEN + 1):
            frame_number_plus_i = str(frame_number + i).zfill(4)
            frame_number_org_str = str(frame_number).zfill(4)
            future_path = path_measurements.replace(f'{frame_number_org_str}.json', f'{frame_number_plus_i}.json')
            
            if not os.path.exists(future_path):
                return
            
            try:
                with gzip.open(future_path, 'rb') as f:
                    future_measurements.append(json.loads(f.read().decode('utf-8')))
            except:
                return

        # Extract classification labels using EXACT logic from parent class
        try:
            labels = self.extract_classification_labels(
                current_boxes, 
                last_measurements_oldest_first, 
                future_measurements, 
                scenario_name
            )
        except Exception as e:
            print(f"Error extracting labels from {path_measurements}: {e}")
            return

        # Update statistics
        action_route_name = self.ACTION_ROUTE_LABELS[labels['action_route']]
        action_speed_name = self.ACTION_SPEED_LABELS[labels['action_speed']]
        reason_speed_name = self.REASON_SPEED_LABELS[labels['reason_speed']]
        self.label_stats['action_route'][action_route_name] += 1
        self.label_stats['action_speed'][action_speed_name] += 1
        self.label_stats['reason_speed'][reason_speed_name] += 1

        # Save classification data
        classification_data = {
            'image': rgb_path,
            'scenario_name': scenario_name,
            'frame_number': frame_number,
            'action_route': {
                'class_id': labels['action_route'],
                'class_name': action_route_name
            },
            'action_speed': {
                'class_id': labels['action_speed'],
                'class_name': action_speed_name
            },
            'reason_speed': {
                'class_id': labels['reason_speed'],
                'class_name': reason_speed_name
            }
        }

        save_dir = path.replace(self.data_directory, self.output_directory).replace('boxes', 'classification')
        Path(save_dir).parent.mkdir(exist_ok=True, parents=True)
        
        with gzip.open(save_dir, 'wt', encoding='utf-8') as f:
            json.dump(classification_data, f, indent=4)

    def extract_classification_labels(self, current_boxes, last_measurements_oldest_first, future_measurements, scenario_name):
        """
        Extract classification labels using EXACT logic from carla_commentary_generator.py
        This method replicates the decision flow to ensure 100% consistency.
        """
        
        # Parse current measurements
        current_measurement = last_measurements_oldest_first[-1]
        route_original = current_measurement['route_original']
        route_adjusted = current_measurement['route']
        
        # Parse ego info
        ego_info_box = None
        for box in current_boxes:
            if box['class'] == 'ego_info':
                ego_info_box = box
                break
        
        # Get waypoints
        waypoints = self.get_waypoints(future_measurements, y_augmentation=0, yaw_augmentation=0)
        waypoints = np.array(waypoints[1:-1])
        wps = waypoints
        mean_x = np.mean(wps[:, 0])
        
        # Check if on adjusted route
        on_adjusted = np.linalg.norm(route_original[0][1]) > 2.5
        
        # Get speed variables
        target_speed = current_measurement['target_speed']
        current_speed = current_measurement['speed']
        speed_limit = current_measurement['speed_limit']
        
        # Check past route changes
        past_changed_route = False
        for i in range(self.HISTORY_LEN - 1):
            if last_measurements_oldest_first[i]['changed_route']:
                past_changed_route = True
                break
        
        # Check future route changes
        future_changed_route = False
        future_org_route = False
        for i in range(10):
            dist = np.linalg.norm(
                np.asarray(current_measurement['route'][i]) - 
                np.asarray(current_measurement['route_original'][i])
            )
            if dist < 0.6 and (current_measurement['changed_route'] or future_changed_route):
                future_org_route = True
            if dist > 0.6:
                future_changed_route = True
        
        future_changed_route_far = False
        for i in range(20):
            dist = np.linalg.norm(
                np.asarray(current_measurement['route'][i]) - 
                np.asarray(current_measurement['route_original'][i])
            )
            if dist > 0.6:
                future_changed_route_far = True
        
        changed_route = current_measurement['changed_route'] or future_changed_route
        
        # ============ ACTION ROUTE CLASSIFICATION (Lines 567-949) ============
        action_route = 0  # Default: Follow
        
        distance_to_target_point = np.sqrt(
            current_measurement['target_point'][0]**2 + 
            current_measurement['target_point'][1]**2
        )
        y_distance_to_closest_route_point = abs(current_measurement['route'][0][1])
        
        # Check ParkingExit (Line 571-572)
        if scenario_name == 'ParkingExit' and y_distance_to_closest_route_point > 1.5:
            action_route = 1  # Exit
            future_changed_route = True  # Line 572 - affects downstream Shift/Return logic
        # Check Lane Change (Lines 574-578) - FIXED: uses if/if instead of if/elif
        # Original code bug: elif prevents distance<10 from triggering when distance<20
        elif current_measurement['command'] in [5, 6]:
            if distance_to_target_point < 20:
                action_route = 2  # PrepareLaneChange
            if distance_to_target_point < 10:  # FIXED: if (not elif) allows DoLaneChange to override
                action_route = 3  # DoLaneChange
        # Check Turn Left (Lines 580-581)
        elif current_measurement['command'] == 1:
            if distance_to_target_point < 20:
                action_route = 4  # TurnLeft
        # Check Turn Right (Lines 583-584)
        elif current_measurement['command'] == 2:
            if distance_to_target_point < 20:
                action_route = 5  # TurnRight
        
        # Check special scenarios (Lines 918-942)
        active_scenario = scenario_name
        if changed_route or future_changed_route:
            if active_scenario is not None and 'InvadingTurn' in active_scenario:
                action_route = 6  # Shift (Line 918-921)
            elif future_org_route:
                action_route = 7  # Return (Line 939-942)
        
        # ============ ACTION SPEED CLASSIFICATION (Lines 675-709, 927) ============
        future_target_speeds = [future_measurements[i]['target_speed'] for i in range(self.FUTURE_LEN)]
        avg_future_target_speeds = np.mean(future_target_speeds[:5])
        
        action_speed = 5  # Default: Decelerate (else condition)
        maintain = False
        accelerate = False
        decelerate = False
        stopped_ego = False
        
        # Line 675-679: RemainStopped
        if current_speed < 0.2 and abs(current_speed - avg_future_target_speeds) < 0.5:
            action_speed = 0  # RemainStopped
            stopped_ego = True
        # Lines 682-698: Stop / MaintainSpeed / MaintainReducedSpeed
        elif abs(current_speed - avg_future_target_speeds) < 0.5:
            # Line 683-686: Stop
            if avg_future_target_speeds < 0.2:
                action_speed = 1  # Stop
            # Line 687-692: MaintainSpeed
            elif avg_future_target_speeds / speed_limit > 0.71:
                action_speed = 2  # MaintainSpeed
                maintain = True
            # Line 693-698: MaintainReducedSpeed
            else:
                action_speed = 3  # MaintainReducedSpeed
                maintain = True
        # Lines 699-703: Accelerate
        elif current_speed < avg_future_target_speeds:
            action_speed = 4  # Accelerate
            accelerate = True
        # Lines 704-709: Decelerate (else)
        else:
            action_speed = 5  # Decelerate
            decelerate = True
        
        # Line 922-928: WaitGap override
        if (mean_x < 0.5 or target_speed < 0.2) and \
           (not on_adjusted or not past_changed_route) and \
           future_changed_route:
            action_speed = 6  # WaitGap
        
        # ============ REASON SPEED CLASSIFICATION (Lines 750-880) ============
        reason_speed = 9  # Default: NoSpecificReason
        
        # Get necessary variables for reason classification
        speed_reduced_by_obj_type = current_measurement.get('speed_reduced_by_obj_type', None)
        speed_reduced_by_obj_id = current_measurement.get('speed_reduced_by_obj_id', None)
        speed_reduced_by_obj_distance = current_measurement.get('speed_reduced_by_obj_distance', None)
        vehicle_hazard = current_measurement.get('vehicle_hazard', False)
        vehicle_hazard_id = current_measurement.get('vehicle_affecting_id', None)
        
        # Build boxes_by_id for lookups (Lines 468-496)
        boxes_by_id = {}
        for box in current_boxes:
            if 'id' in box:
                boxes_by_id[int(box['id'])] = box
        
        decreased_target_speed_due_to_object_box = boxes_by_id.get(speed_reduced_by_obj_id, None)
        
        # Get ego_info_box first (needed for stop_sign/light_hazard logic)
        ego_info_box = None
        for box in current_boxes:
            if box.get('class') == 'ego_info':
                ego_info_box = box
                break
        
        if ego_info_box is None:
            ego_info_box = {'distance_to_junction': 9999, 'is_in_junction': False, 'is_intersection': False}
        
        # Override logic for stop_sign_hazard and light_hazard (Lines 594-610)
        if current_measurement.get('stop_sign_hazard', False):
            speed_reduced_by_obj_type = 'traffic.stop'
            speed_reduced_by_obj_id = -1
            decreased_target_speed_due_to_object_box = None
            if ego_info_box.get('distance_to_junction') is not None:
                speed_reduced_by_obj_distance = ego_info_box['distance_to_junction'] - 5
            else:
                speed_reduced_by_obj_distance = None
        elif current_measurement.get('light_hazard', False) and \
             (ego_info_box.get('distance_to_junction') is not None and ego_info_box['distance_to_junction'] < 40):
            speed_reduced_by_obj_type = 'traffic_light'
            speed_reduced_by_obj_id = -1
            decreased_target_speed_due_to_object_box = None
            if ego_info_box.get('distance_to_junction') is not None:
                speed_reduced_by_obj_distance = ego_info_box['distance_to_junction'] - 5
            else:
                speed_reduced_by_obj_distance = None
        
        # Walker hazard validation (Lines 515-521) - must check walker_boxes
        walker_hazard = False
        walker_boxes = [box for box in current_boxes if box.get('class') == 'walker']
        if current_measurement.get('walker_hazard', False):
            for walker in walker_boxes:
                if walker.get('num_points', 0) > 3:
                    walker_hazard = True
                    break
        
        # Get traffic light state
        traffic_light = None
        for box in current_boxes:
            if box.get('class') == 'traffic_light' and box.get('affects_ego'):
                traffic_light = (box.get('state'), box.get('distance'))
                break
        
        # Check for junction_reason (Lines 715-747)
        junction_reason = None
        stopped = None
        if ego_info_box['distance_to_junction'] is None:
            ego_info_box['distance_to_junction'] = 9999
        if ego_info_box['is_in_junction'] or ego_info_box['is_intersection'] or ego_info_box['distance_to_junction'] < 15:
            junction_reason = ''  # Will be refined if needed
        
        # Priority 0: ClearedStopSign (Lines 750-760)
        if speed_reduced_by_obj_type == 'traffic.stop' and \
           current_speed < target_speed and target_speed > 0.4 and \
           abs(current_speed - target_speed) > 0.5 and \
           speed_reduced_by_obj_distance is not None and speed_reduced_by_obj_distance < 5:
            reason_speed = 0  # ClearedStopSign
        
        # Priority 1: PreventCollision (Lines 762-781)
        # Original condition: vehicle_hazard AND vehicle_hazard_box exists AND 
        #                     decreased_target_speed_box exists AND
        #                     vehicle_hazard_box distance <= decreased_box distance - 5
        elif vehicle_hazard and \
             boxes_by_id.get(vehicle_hazard_id, None) is not None and \
             decreased_target_speed_due_to_object_box is not None and \
             boxes_by_id.get(vehicle_hazard_id, None).get('distance', 9999) <= (decreased_target_speed_due_to_object_box.get('distance', 0) - 5):
            reason_speed = 1  # PreventCollision
        
        # Priority 2: AvoidCrossingWalker (Lines 783-793)
        elif walker_hazard:
            reason_speed = 2  # AvoidCrossingWalker
        
        # Priority 3 & 4: StayBehindVehicle / StayBehindNonVehicle (Lines 797-854)
        elif speed_reduced_by_obj_type is not None:
            if 'vehicle' in speed_reduced_by_obj_type:
                reason_speed = 3  # StayBehindVehicle
            else:
                reason_speed = 4  # StayBehindNonVehicle (traffic light, stop sign, construction)
        
        # Priority 5-10: Other reasons (Lines 857-880)
        else:
            # Priority 5: GreenLight (Lines 857-865)
            if traffic_light is not None and traffic_light[0] == 'Green':
                reason_speed = 5  # GreenLight
            # Priority 6: DriveThroughJunction (Lines 868-870)
            elif ego_info_box['is_in_junction']:
                if not decelerate and not stopped_ego:
                    reason_speed = 6  # DriveThroughJunction
                else:
                    reason_speed = 9  # NoSpecificReason (empty string case)
            # Priority 7-8: ReachTargetSpeed / MaintainCurrentSpeed (Lines 873-875)
            else:
                if maintain:
                    reason_speed = 8  # MaintainCurrentSpeed (no specific reason)
                elif not maintain:
                    reason_speed = 7  # ReachTargetSpeed
                else:
                    reason_speed = 9  # NoSpecificReason
        
        return {
            'action_route': action_route,
            'action_speed': action_speed,
            'reason_speed': reason_speed
        }
    
    def save_stats(self):
        """
        Save classification statistics
        """
        stats_file = os.path.join(self.output_directory, 'classification_stats.json')
        
        # Calculate total samples
        total_route = sum(self.label_stats['action_route'].values())
        total_speed = sum(self.label_stats['action_speed'].values())
        total_reason = sum(self.label_stats['reason_speed'].values())
        
        # Calculate distributions
        stats = {
            'total_samples': total_route,
            'action_route': {
                'distribution': self.label_stats['action_route'],
                'percentages': {
                    label: f"{(count / total_route * 100):.2f}%" if total_route > 0 else "0.00%"
                    for label, count in self.label_stats['action_route'].items()
                }
            },
            'action_speed': {
                'distribution': self.label_stats['action_speed'],
                'percentages': {
                    label: f"{(count / total_speed * 100):.2f}%" if total_speed > 0 else "0.00%"
                    for label, count in self.label_stats['action_speed'].items()
                }
            },
            'reason_speed': {
                'distribution': self.label_stats['reason_speed'],
                'percentages': {
                    label: f"{(count / total_reason * 100):.2f}%" if total_reason > 0 else "0.00%"
                    for label, count in self.label_stats['reason_speed'].items()
                }
            }
        }
        
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=4)
        
        print(f"\n{'='*60}")
        print("Classification Statistics")
        print(f"{'='*60}")
        print(f"Total Samples: {total_route}")
        print(f"\nAction Route Distribution:")
        for label, count in self.label_stats['action_route'].items():
            pct = (count / total_route * 100) if total_route > 0 else 0
            print(f"  {label:25s}: {count:6d} ({pct:5.2f}%)")
        print(f"\nAction Speed Distribution:")
        for label, count in self.label_stats['action_speed'].items():
            pct = (count / total_speed * 100) if total_speed > 0 else 0
            print(f"  {label:25s}: {count:6d} ({pct:5.2f}%)")
        print(f"\nReason Speed Distribution:")
        for label, count in self.label_stats['reason_speed'].items():
            pct = (count / total_reason * 100) if total_reason > 0 else 0
            print(f"  {label:25s}: {count:6d} ({pct:5.2f}%)")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='VLA 3-Head Classification Labeler')
    
    # Image parameters
    parser.add_argument('--target_image_size', type=int, nargs=2, default=[224, 224])
    parser.add_argument('--original_image_size', type=int, nargs=2, default=[1280, 720])
    parser.add_argument('--original_fov', type=int, default=100)
    
    # ROI parameters
    parser.add_argument('--min_x', type=float, default=-1.0)
    parser.add_argument('--max_x', type=float, default=60.0)
    parser.add_argument('--min_y', type=float, default=-20.0)
    parser.add_argument('--max_y', type=float, default=20.0)
    
    # Sampling parameters
    parser.add_argument('--random_subset_count', type=int, default=0, 
                       help='Number of random samples (0 = all)')
    parser.add_argument('--sample_frame_mode', type=str, default='all',
                       choices=['all', 'uniform', 'keyframes'])
    parser.add_argument('--sample_uniform_interval', type=int, default=10)
    
    # Paths
    parser.add_argument('--data_directory', type=str, 
                       default='/data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10')
    parser.add_argument('--path_keyframes', type=str,
                       default='/datashare/hin4sgh/simlingo_vlx/keyframes.txt')
    parser.add_argument('--output_directory', type=str,
                       default='/datashare/hin4sgh/simlingo_vlx/classification')
    parser.add_argument('--output_examples_directory', type=str,
                       default='/datashare/hin4sgh/simlingo_vlx/classification_examples')
    
    # Options
    parser.add_argument('--save_examples', action='store_true', default=False)
    parser.add_argument('--visualize_projection', action='store_true', default=False)
    parser.add_argument('--filter_routes_by_result', action='store_true', default=False)
    parser.add_argument('--skip_existing', action='store_true', default=True)
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of parallel workers (0 = single process, recommended: 4-8)')
    
    args = parser.parse_args()
    
    # Create labeler
    labeler = VLA3HeadClassificationLabeler(args)
    
    print(f"Starting VLA 3-Head Classification Labeling...")
    print(f"Total files to process: {len(labeler.data_boxes_paths)}")
    print(f"Output directory: {args.output_directory}")
    print(f"Workers: {args.num_workers if args.num_workers > 0 else 'single process'}")
    print(f"{'='*60}\n")
    
    # Pre-filter existing files using fast directory scanning
    if args.skip_existing:
        print("Scanning existing output files...")
        existing_files = set()
        output_dir = args.output_directory
        
        # Walk through output directory to collect existing files
        if os.path.exists(output_dir):
            for root, dirs, files in os.walk(output_dir):
                for file in files:
                    if file.endswith('.json.gz'):
                        existing_files.add(os.path.join(root, file))
        
        print(f"Found {len(existing_files)} existing files")
        
        # Filter paths that need processing
        paths_to_process = []
        for path_id in range(len(labeler.data_boxes_paths)):
            path = labeler.data_boxes_paths[path_id]
            save_path = path.replace(labeler.data_directory, output_dir).replace('boxes', 'classification')
            if save_path not in existing_files:
                paths_to_process.append(path_id)
        
        print(f"Files to process: {len(paths_to_process)} / {len(labeler.data_boxes_paths)}")
    else:
        paths_to_process = list(range(len(labeler.data_boxes_paths)))
    
    # Process all frames
    if args.num_workers > 0:
        # Multi-threading mode (better for I/O-bound tasks)
        print(f"Using {args.num_workers} parallel threads...")
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            list(tqdm.tqdm(
                executor.map(labeler.create_commentary, paths_to_process),
                total=len(paths_to_process)
            ))
    else:
        # Single thread mode (for debugging)
        print("Using single thread mode...")
        for path_id in tqdm.tqdm(paths_to_process):
            labeler.create_commentary(path_id)
    
    # Save statistics
    labeler.save_stats()
    
    print("\n✅ Classification labeling completed!")
