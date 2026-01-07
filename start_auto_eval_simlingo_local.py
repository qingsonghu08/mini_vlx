#!/usr/bin/env python3
"""
Local evaluation script for SimLingo without LSF
Runs evaluation routes using simple process management
"""

import os
import subprocess
import time
import ujson
import shutil
from tqdm.autonotebook import tqdm
from datetime import datetime
import json
import multiprocessing
import threading
import signal
import sys
from pathlib import Path
import subprocess

class EvalLogger:
    """Logger for tracking evaluation progress and results"""
    
    def __init__(self, log_file_path):
        self.log_file_path = log_file_path
        self.route_tracking = {}  # Track each route's status
        self.start_time = datetime.now()
        
        # Create log file and write header
        with open(self.log_file_path, 'w', encoding='utf-8') as f:
            f.write(f"=== SimLingo Local Evaluation Log ===\n")
            f.write(f"Start Time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Log File: {log_file_path}\n")
            f.write("=" * 50 + "\n\n")
    
    def log(self, message):
        """Log a message with timestamp"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_message = f"[{timestamp}] {message}\n"
        
        # Write to file
        with open(self.log_file_path, 'a', encoding='utf-8') as f:
            f.write(log_message)
        
        # Also print to console
        print(log_message.strip())
    
    def track_route_submit(self, route_id, process_id, tries_left, total_tries, log_file):
        """Track when a route is submitted"""
        if route_id not in self.route_tracking:
            self.route_tracking[route_id] = {
                'submissions': [],
                'completions': [],
                'kills': [],
                'final_status': 'unknown'
            }
        
        self.route_tracking[route_id]['submissions'].append({
            'time': datetime.now(),
            'process_id': process_id,
            'tries_left': tries_left
        })
        
        current_try = total_tries - tries_left 
        self.log(f"🚀 Starting route {route_id}, tries: {current_try}/{total_tries}, PID: {process_id}, 📝: {log_file}")
    
    def track_route_complete(self, route_id):
        """Track when a route completes successfully"""
        if route_id not in self.route_tracking:
            self.route_tracking[route_id] = {
                'submissions': [],
                'completions': [],
                'kills': [],
                'final_status': 'unknown'
            }
        
        self.route_tracking[route_id]['completions'].append({
            'time': datetime.now()
        })
        
        self.route_tracking[route_id]['final_status'] = 'completed'
        self.log(f"✅ Route {route_id} completed successfully")
    
    def track_route_kill(self, route_id, process_id, reason=""):
        """Track when a route process is killed"""
        if route_id not in self.route_tracking:
            self.route_tracking[route_id] = {
                'submissions': [],
                'completions': [],
                'kills': [],
                'final_status': 'unknown'
            }
        
        self.route_tracking[route_id]['kills'].append({
            'time': datetime.now(),
            'process_id': process_id,
            'reason': reason
        })
        
        if reason:
            self.log(f"❌ Route {route_id} process {process_id} killed, due to {reason}")
        else:
            self.log(f"❌ Route {route_id} process {process_id} killed")
    
    def track_route_failed(self, route_id):
        """Track when a route fails after all tries"""
        if route_id in self.route_tracking:
            self.route_tracking[route_id]['final_status'] = 'failed'
            self.log(f"💀 Route {route_id} failed after all tries")
    
    def generate_summary(self):
        """Generate final summary report"""
        end_time = datetime.now()
        duration = end_time - self.start_time
        
        # Categorize routes
        completed_routes = []
        one_try_routes = []
        multiple_try_routes = []
        failed_routes = []
        
        for route_id, tracking in self.route_tracking.items():
            if tracking['final_status'] == 'completed':
                completed_routes.append(route_id)
                if len(tracking['submissions']) == 1:
                    one_try_routes.append(route_id)
                else:
                    multiple_try_routes.append(route_id)
            elif tracking['final_status'] == 'failed':
                failed_routes.append(route_id)
        
        # Write summary to log file
        with open(self.log_file_path, 'a', encoding='utf-8') as f:
            f.write("\n" + "=" * 50 + "\n")
            f.write("FINAL EVALUATION SUMMARY\n")
            f.write("=" * 50 + "\n")
            f.write(f"End Time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Duration: {duration}\n")
            f.write(f"Total Routes: {len(self.route_tracking)}\n\n")
            
            f.write(f"✅ Successfully Completed: {len(completed_routes)} routes\n")
            f.write(f"   - One-try completions: {len(one_try_routes)} routes\n")
            f.write(f"   - Multiple-try completions: {len(multiple_try_routes)} routes\n")
            f.write(f"💀 Failed after all tries: {len(failed_routes)} routes\n\n")
            
            if completed_routes:
                f.write("Completed Routes:\n")
                route_list = [route_id for route_id in sorted(completed_routes, key=int)]
                f.write(f"  {route_list}\n\n")
            
            if one_try_routes:
                f.write("One-try Completions:\n")
                route_list = [route_id for route_id in sorted(one_try_routes, key=int)]
                f.write(f"  {route_list}\n\n")
            
            if multiple_try_routes:
                f.write("Multiple-try Completions:\n")
                route_list = [route_id for route_id in sorted(multiple_try_routes, key=int)]
                f.write(f"  {route_list}\n\n")
            
            if failed_routes:
                f.write("Failed Routes:\n")
                route_list = [route_id for route_id in sorted(failed_routes, key=int)]
                f.write(f"  {route_list}\n\n")
        
        # Also print summary to console
        print(f"\n{'='*50}")
        print("FINAL EVALUATION SUMMARY")
        print(f"{'='*50}")
        print(f"✅ Successfully Completed: {len(completed_routes)} routes")
        print(f"   - One-try completions: {len(one_try_routes)} routes")
        print(f"   - Multiple-try completions: {len(multiple_try_routes)} routes")
        print(f"💀 Failed after all tries: {len(failed_routes)} routes")
        print(f"📊 Log saved to: {self.log_file_path}")

class GPUManager:
    """Manages GPU allocation for processes"""
    
    def __init__(self, specified_gpus=None):
        self.available_gpus = self._detect_gpus(specified_gpus)
        self.allocated_gpus = set()
        self.lock = threading.Lock()
        if specified_gpus:
            print(f"Using specified GPUs: {specified_gpus}")
            print(f"Available GPUs after filtering: {self.available_gpus}")
        else:
            print(f"Auto-detected {len(self.available_gpus)} available GPUs: {self.available_gpus}")
    
    def _detect_gpus(self, specified_gpus=None):
        """Detect available GPUs using nvidia-smi, optionally filtered by specified_gpus"""
        try:
            # Run nvidia-smi to get GPU information
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,name,memory.free', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, check=True
            )
            
            all_gpus = []
            for line in result.stdout.strip().split('\n'):
                if line.strip():
                    parts = line.split(', ')
                    gpu_id = int(parts[0])
                    gpu_name = parts[1]
                    memory_free = int(parts[2])
                    
                    # Only include GPUs with at least 4GB free memory
                    if memory_free > 4000:
                        all_gpus.append(gpu_id)
                        print(f"GPU {gpu_id}: {gpu_name} ({memory_free}MB free)")
                    else:
                        print(f"GPU {gpu_id}: {gpu_name} ({memory_free}MB free) - Skipping (insufficient memory)")
            
            # Filter by specified GPUs if provided
            if specified_gpus is not None:
                filtered_gpus = []
                for gpu_id in specified_gpus:
                    if gpu_id in all_gpus:
                        filtered_gpus.append(gpu_id)
                    else:
                        print(f"Warning: Specified GPU {gpu_id} is not available or has insufficient memory")
                
                if not filtered_gpus:
                    print("Error: None of the specified GPUs are available!")
                    print(f"Available GPUs: {all_gpus}")
                    print(f"Specified GPUs: {specified_gpus}")
                    raise ValueError("No specified GPUs are available")
                
                return filtered_gpus
            else:
                return all_gpus
            
        except (subprocess.CalledProcessError, FileNotFoundError, IndexError):
            if specified_gpus is not None:
                print(f"Warning: Could not detect GPUs using nvidia-smi, using specified GPUs: {specified_gpus}")
                return specified_gpus
            else:
                print("Warning: Could not detect GPUs using nvidia-smi, falling back to GPU 0")
                return [0]
    
    def allocate_gpu(self, exclude_gpus=None):
        """Allocate an available GPU with real-time availability check, optionally excluding certain GPUs"""
        if exclude_gpus is None:
            exclude_gpus = set()
            
        with self.lock:
            # Get current GPU status
            gpu_utilization = self.get_gpu_utilization()
            
            available_gpus = []
            for gpu_id in self.available_gpus:
                if gpu_id in self.allocated_gpus or gpu_id in exclude_gpus:
                    continue  # Already allocated or excluded
                
                # Check if GPU is actually available (low utilization and sufficient memory)
                if gpu_id in gpu_utilization:
                    stats = gpu_utilization[gpu_id]
                    # GPU is available if: utilization < 80% AND free memory > 4GB
                    if stats['gpu_util'] < 80 and stats['mem_free'] > 4000:
                        available_gpus.append((gpu_id, stats['gpu_util'], stats['mem_free']))
                else:
                    # If we can't get stats, assume it's available (fallback behavior)
                    available_gpus.append((gpu_id, 0, 8000))
            
            if not available_gpus:
                # If no GPUs available due to exclusions, try again without exclusions as last resort
                if exclude_gpus:
                    return self.allocate_gpu(exclude_gpus=set())
                return None
            
            # Sort by utilization (prefer less utilized GPUs) and then by free memory (prefer more free memory)
            available_gpus.sort(key=lambda x: (x[1], -x[2]))
            
            gpu_id = available_gpus[0][0]
            self.allocated_gpus.add(gpu_id)
            
            excluded_info = f" (excluding {list(exclude_gpus)})" if exclude_gpus else ""
            print(f"Allocated GPU {gpu_id} (util: {available_gpus[0][1]}%, free_mem: {available_gpus[0][2]}MB){excluded_info}")
            return gpu_id
    
    def release_gpu(self, gpu_id):
        """Release a GPU and optionally clear its memory"""
        with self.lock:
            if gpu_id in self.allocated_gpus:
                self.allocated_gpus.discard(gpu_id)
                print(f"Released GPU {gpu_id}")
                
                # Force GPU memory cleanup to ensure it's available for next job
                try:
                    # This helps clear any lingering GPU memory from the previous process
                    subprocess.run(f"CUDA_VISIBLE_DEVICES={gpu_id} python -c 'import torch; torch.cuda.empty_cache()' 2>/dev/null || true", 
                                 shell=True, timeout=5)
                except:
                    pass  # Ignore errors, this is just a cleanup attempt
    
    def get_gpu_utilization(self):
        """Get current GPU utilization info"""
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, check=True
            )
            
            utilization = {}
            for line in result.stdout.strip().split('\n'):
                if line.strip():
                    parts = line.split(', ')
                    gpu_id = int(parts[0])
                    gpu_util = int(parts[1])
                    mem_used = int(parts[2])
                    mem_total = int(parts[3])
                    
                    utilization[gpu_id] = {
                        'gpu_util': gpu_util,
                        'mem_used': mem_used,
                        'mem_total': mem_total,
                        'mem_free': mem_total - mem_used
                    }
            
            return utilization
            
        except (subprocess.CalledProcessError, FileNotFoundError, IndexError):
            return {}
    
    def refresh_available_gpus(self):
        """Refresh the list of available GPUs based on current system state"""
        with self.lock:
            current_utilization = self.get_gpu_utilization()
            
            # Re-check all our specified GPUs for availability
            refreshed_gpus = []
            for gpu_id in self.available_gpus:
                if gpu_id in current_utilization:
                    stats = current_utilization[gpu_id]
                    # GPU is considered available if it has sufficient memory
                    if stats['mem_free'] > 4000:
                        refreshed_gpus.append(gpu_id)
                        
            if len(refreshed_gpus) != len(self.available_gpus):
                old_count = len(self.available_gpus)
                self.available_gpus = refreshed_gpus
                print(f"GPU availability changed: {old_count} -> {len(self.available_gpus)} available GPUs: {self.available_gpus}")
            
            return len(refreshed_gpus)

class ProcessManager:
    """Manages running processes for route evaluation"""
    
    def __init__(self, max_parallel_jobs=4, specified_gpus=None):
        self.max_parallel_jobs = max_parallel_jobs
        self.running_processes = {}  # {route_id: process_info}
        self.port_manager = PortManager()
        self.gpu_manager = GPUManager(specified_gpus)
        self.lock = threading.Lock()
        
        # Adjust max_parallel_jobs based on available GPUs
        if len(self.gpu_manager.available_gpus) < max_parallel_jobs:
            self.max_parallel_jobs = len(self.gpu_manager.available_gpus)
            print(f"Adjusted max parallel jobs to {self.max_parallel_jobs} based on available GPUs")
    
    def can_start_new_job(self):
        """Check if we can start a new job"""
        with self.lock:
            return len(self.running_processes) < self.max_parallel_jobs
    
    def start_job(self, job, logger):
        """Start a new evaluation job with dynamic GPU availability checking and retry logic"""
        if not self.can_start_new_job():
            return False
        
        route_id = job["route_id"]
        ports = self.port_manager.allocate_ports()
        if not ports:
            return False
        
        # Initialize failed_gpus tracking for this route if not exists
        if not hasattr(job, 'failed_gpus'):
            job['failed_gpus'] = set()
        
        # Try to allocate GPU with multiple attempts, avoiding previously failed GPUs
        max_gpu_attempts = 5  # Increased attempts for better GPU retry
        gpu_id = None
        
        for attempt in range(max_gpu_attempts):
            # Try to get an available GPU, excluding ones that failed for this route
            gpu_id = self.gpu_manager.allocate_gpu(exclude_gpus=job.get('failed_gpus', set()))
            if gpu_id is not None:
                break
            
            if attempt < max_gpu_attempts - 1:
                logger.log(f"No suitable GPU available for route {route_id}, attempt {attempt + 1}/{max_gpu_attempts}. Refreshing GPU status...")
                # Refresh GPU availability and wait a bit
                self.gpu_manager.refresh_available_gpus()
                time.sleep(3)
        
        if gpu_id is None:
            self.port_manager.release_ports(ports)
            available_gpus = [g for g in self.gpu_manager.available_gpus if g not in job.get('failed_gpus', set())]
            logger.log(f"Failed to allocate GPU for route {route_id} after {max_gpu_attempts} attempts. Available GPUs: {available_gpus}, Failed GPUs for this route: {job.get('failed_gpus', set())}")
            return False
        
        # Double-check GPU availability right before starting the process
        gpu_status = self.gpu_manager.get_gpu_utilization()
        if gpu_id in gpu_status:
            stats = gpu_status[gpu_id]
            if stats['gpu_util'] > 90 or stats['mem_free'] < 3000:
                logger.log(f"GPU {gpu_id} became unavailable (util: {stats['gpu_util']}%, free_mem: {stats['mem_free']}MB), marking as failed for route {route_id}")
                # Mark this GPU as failed for this specific route
                job['failed_gpus'].add(gpu_id)
                self.gpu_manager.release_gpu(gpu_id)
                self.port_manager.release_ports(ports)
                return False
        
        # Generate command with GPU
        command = self._generate_command(job, ports, gpu_id)
        
        # Increment total attempts counter
        job['total_attempts'] += 1
        
        # Check if we've exceeded maximum total attempts
        if job['total_attempts'] > job.get('max_total_attempts', job['total_tries'] * 3):
            logger.log(f"Route {route_id} exceeded maximum total attempts ({job['total_attempts']}), marking as failed")
            job['tries'] = 0  # Force exhaustion
            self.port_manager.release_ports(ports)
            self.gpu_manager.release_gpu(gpu_id)
            return False
        
        # Start process
        try:
            # Set CUDA_VISIBLE_DEVICES environment variable
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
            
            # Add GPU info to environment for debugging
            env['SIMLINGO_GPU_ID'] = str(gpu_id) 
            env['SIMLINGO_ROUTE_ID'] = str(route_id)
            
            # Generate unique timestamp for this execution
            run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]  # Include milliseconds
            
            # Create timestamped log and error files (but keep result file unchanged)
            base_log_file = job["log_file"]
            base_err_file = job["err_file"]
            
            # Insert timestamp before file extension for log and error files
            log_file_parts = base_log_file.rsplit('.', 1)
            err_file_parts = base_err_file.rsplit('.', 1)
            
            timestamped_log_file = f"{log_file_parts[0]}_{run_timestamp}.{log_file_parts[1]}"
            timestamped_err_file = f"{err_file_parts[0]}_{run_timestamp}.{err_file_parts[1]}"
            
            process = subprocess.Popen(
                command,
                shell=True,
                stdout=open(timestamped_log_file, 'w'),
                stderr=open(timestamped_err_file, 'w'),
                preexec_fn=os.setsid,  # Create new process group
                env=env
            )
            
            # Store timestamped file paths for monitoring
            job["actual_log_file"] = timestamped_log_file
            job["actual_err_file"] = timestamped_err_file
            
            with self.lock:
                self.running_processes[route_id] = {
                    'process': process,
                    'ports': ports,
                    'gpu_id': gpu_id,
                    'job': job,
                    'start_time': time.time()
                }
                
                # Track this process in the tracking file for bash cleanup
                try:
                    with open(process_tracking_file, 'a') as f:
                        f.write(f"STARTED:{ports['world_port']}:{ports['tm_port']}:{time.time()}\n")
                except:
                    pass
            
            logger.track_route_submit(route_id, process.pid, job["tries"], job["total_tries"], timestamped_log_file)
            
            # Log detailed GPU allocation info
            attempt_info = f"attempt {job['total_attempts']}/{job.get('max_total_attempts', job['total_tries'] * 3)}"
            if gpu_id in gpu_status:
                stats = gpu_status[gpu_id]
                logger.log(f"✅ Started route {route_id} on GPU {gpu_id} (util: {stats['gpu_util']}%, free_mem: {stats['mem_free']}MB, ports: {ports['world_port']}/{ports['tm_port']}, {attempt_info})")
            else:
                logger.log(f"✅ Started route {route_id} on GPU {gpu_id} (ports: {ports['world_port']}/{ports['tm_port']}, {attempt_info})")
            
            return True
            
        except Exception as e:
            self.port_manager.release_ports(ports)
            self.gpu_manager.release_gpu(gpu_id)
            logger.log(f"Failed to start job for route {route_id}: {e}")
            return False
    
    def _generate_command(self, job, ports, gpu_id):
        """Generate the evaluation command"""
        cfg = job["cfg"]
        route = job["route"]
        route_id = job["route_id"]
        seed = job["seed"]
        viz_path = job["viz_path"]
        result_file = job["result_file"]
        
        # Environment setup
        env_setup = f"""
export CARLA_ROOT={cfg["carla_root"]}
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/leaderboard
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/scenario_runner
export SCENARIO_RUNNER_ROOT={cfg["repo_root"]}/Bench2Drive/scenario_runner
export SAVE_PATH={viz_path}
export CUDA_VISIBLE_DEVICES={gpu_id}
"""
        
        # Evaluation command with proper cleanup
        eval_cmd = f"""
cd {cfg["repo_root"]}
echo "Using GPU {gpu_id} for route {route_id} on ports {ports['world_port']}/{ports['tm_port']}"

# Function to cleanup CARLA on exit - only processes using our specific ports
cleanup_carla() {{
    # Only run cleanup once - use a lock file to prevent multiple cleanups
    local cleanup_lock="/tmp/cleanup_{route_id}_{ports['world_port']}.lock"
    if [[ -f "$cleanup_lock" ]]; then
        echo "Cleanup already in progress for route {route_id}, skipping..."
        return
    fi
    
    touch "$cleanup_lock"
    echo "Cleaning up CARLA processes for route {route_id} (ports {ports['world_port']}/{ports['tm_port']})..."
    
    # Kill CARLA processes using our exact ports with word boundaries to avoid partial matches
    pkill -f "CarlaUE4.*-world-port={ports['world_port']}\\b" || true
    pkill -f "CarlaUE4.*-carla-rpc-port={ports['world_port']}\\b" || true
    pkill -f "CarlaUE4.*-tm-port={ports['tm_port']}\\b" || true
    
    # Wait for graceful shutdown
    sleep 2
    
    # Force kill if still running - still with exact port matching
    pkill -9 -f "CarlaUE4.*-world-port={ports['world_port']}\\b" || true
    pkill -9 -f "CarlaUE4.*-carla-rpc-port={ports['world_port']}\\b" || true
    pkill -9 -f "CarlaUE4.*-tm-port={ports['tm_port']}\\b" || true
    
    echo "CARLA cleanup completed for route {route_id}"
    rm -f "$cleanup_lock"
}}

# Set trap to cleanup on exit
trap cleanup_carla EXIT INT TERM

python -u {cfg["repo_root"]}/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py \
--routes={route} \
--repetitions=1 \
--track=SENSORS \
--checkpoint={result_file} \
--timeout=600 \
--agent={cfg["agent_file"]} \
--agent-config={cfg["model_checkpoint"]} \
--traffic-manager-seed={seed} \
--port={ports['world_port']} \
--traffic-manager-port={ports['tm_port']} \
--gpu-rank={gpu_id}

# Note: cleanup_carla will be called by the trap, no need to call it explicitly
"""
        
        return env_setup + eval_cmd
    
    def check_and_cleanup_jobs(self, logger):
        """Check running jobs and clean up completed/failed ones"""
        completed_jobs = []
        
        with self.lock:
            for route_id, proc_info in list(self.running_processes.items()):
                process = proc_info['process']
                job = proc_info['job']
                
                # Check if process is still running
                if process.poll() is not None:
                    # Process finished
                    self.port_manager.release_ports(proc_info['ports'])
                    self.gpu_manager.release_gpu(proc_info['gpu_id'])
                    completed_jobs.append((route_id, job, process.returncode))
                    del self.running_processes[route_id]
                else:
                    # Check for timeout or error conditions
                    runtime = time.time() - proc_info['start_time']
                    if runtime > 3600:  # 1 hour timeout
                        logger.track_route_kill(route_id, process.pid, "timeout")
                        logger.log(f"Route {route_id} timed out after {runtime:.1f} seconds, killing process and CARLA")
                        
                        # Decrement tries for timeout
                        job['tries'] -= 1
                        logger.log(f"Decremented tries for route {route_id} due to timeout, tries remaining: {job['tries']}")
                        
                        self._kill_process_group(process.pid)
                        self.port_manager.release_ports(proc_info['ports'])
                        self.gpu_manager.release_gpu(proc_info['gpu_id'])
                        completed_jobs.append((route_id, job, -1))  # Timeout
                        del self.running_processes[route_id]
                    else:
                        # Check if the log file shows any errors that require immediate termination
                        # This implements the same error monitoring as the original LSF script
                        try:
                            # Check the actual timestamped log file if it exists
                            log_file_to_check = job.get('actual_log_file', job['log_file'])
                            if os.path.exists(log_file_to_check):
                                with open(log_file_to_check, 'r') as f:
                                    lines = f.readlines()
                                
                                if len(lines) > 0:
                                    # Check for critical errors (same patterns as original script)
                                    kill_reason = ""
                                    
                                    # Check for watchdog exception
                                    if any(["Watchdog exception" in line for line in lines]):
                                        kill_reason = "Watchdog exception"
                                    # Check for engine crash
                                    elif "Engine crash handling finished; re-raising signal 11 for the default handler. Good bye.\n" in lines:
                                        kill_reason = "Re-raising signal 11"
                                    # Check for agent crash
                                    elif "\x1b[91mStopping the route, the agent has crashed:\n" in lines:
                                        kill_reason = "Agent crashed"
                                    # Check for simulator timeout
                                    elif any(["while waiting for the simulator, make sure the simulator is ready and connected" in line for line in lines]):
                                        kill_reason = "Time out waiting for simulator"
                                    # Check for sensor timeout
                                    elif any(["sensor took too long to send their data" in line for line in lines]):
                                        kill_reason = "Sensor timeout"
                                    # Check for other common CARLA errors
                                    elif any(["CARLA has crashed" in line for line in lines]):
                                        kill_reason = "CARLA crashed"
                                    elif any(["Connection refused" in line for line in lines]):
                                        kill_reason = "Connection refused"
                                    elif any(["Failed to connect to CARLA" in line for line in lines]):
                                        kill_reason = "Failed to connect to CARLA"
                                    
                                    # If we found a critical error, kill the process
                                    if kill_reason:
                                        logger.track_route_kill(route_id, process.pid, kill_reason)
                                        logger.log(f"Route {route_id} detected error: {kill_reason}, killing process")
                                        
                                        # Decrement tries for critical errors
                                        job['tries'] -= 1
                                        logger.log(f"Decremented tries for route {route_id} due to {kill_reason}, tries remaining: {job['tries']}")
                                        
                                        # If it's a GPU-related error, mark the GPU as failed for this route
                                        if any(gpu_error in kill_reason.lower() for gpu_error in ['gpu', 'cuda', 'memory']):
                                            if 'failed_gpus' not in job:
                                                job['failed_gpus'] = set()
                                            job['failed_gpus'].add(proc_info['gpu_id'])
                                            logger.log(f"Marked GPU {proc_info['gpu_id']} as failed for route {route_id} due to {kill_reason}")
                                        
                                        self._kill_process_group(process.pid)
                                        self.port_manager.release_ports(proc_info['ports'])
                                        self.gpu_manager.release_gpu(proc_info['gpu_id'])
                                        completed_jobs.append((route_id, job, -2))  # Error-based kill
                                        del self.running_processes[route_id]
                        except Exception as e:
                            # Ignore file reading errors but log them
                            logger.log(f"Warning: Could not read log file for route {route_id}: {e}")
        
        return completed_jobs
    
    def _kill_process_group(self, pid):
        """Kill entire process group including only associated CARLA processes"""
        try:
            # First, try to find and kill CARLA processes spawned by this specific evaluation
            route_id = None
            proc_info = None
            for rid, info in self.running_processes.items():
                if info['process'].pid == pid:
                    route_id = rid
                    proc_info = info
                    break
            
            # Kill only CARLA processes that match our specific ports
            if route_id and proc_info and 'ports' in proc_info:
                world_port = proc_info['ports']['world_port']
                tm_port = proc_info['ports']['tm_port']
                
                print(f"Killing CARLA processes for route {route_id} using ports {world_port}/{tm_port}")
                
                # Kill CARLA processes using our specific ports - be very precise
                try:
                    # Use exact port matching to avoid killing other CARLA instances
                    subprocess.run(f"pkill -f 'CarlaUE4.*-world-port={world_port}\\b'", shell=True, timeout=5)
                    subprocess.run(f"pkill -f 'CarlaUE4.*-carla-rpc-port={world_port}\\b'", shell=True, timeout=5)
                    subprocess.run(f"pkill -f 'CarlaUE4.*-tm-port={tm_port}\\b'", shell=True, timeout=5)
                    
                    # Wait a moment
                    time.sleep(1)
                    
                    # Force kill if still running with exact port match
                    subprocess.run(f"pkill -9 -f 'CarlaUE4.*-world-port={world_port}\\b'", shell=True, timeout=3)
                    subprocess.run(f"pkill -9 -f 'CarlaUE4.*-carla-rpc-port={world_port}\\b'", shell=True, timeout=3)
                    subprocess.run(f"pkill -9 -f 'CarlaUE4.*-tm-port={tm_port}\\b'", shell=True, timeout=3)
                    
                except Exception as e:
                    print(f"Error killing CARLA processes for ports {world_port}/{tm_port}: {e}")
            
            # Kill the main process group (leaderboard evaluator)
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
                time.sleep(2)
                
                # Force kill if still running
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except:
                    pass
            except Exception as e:
                print(f"Error killing process group {pid}: {e}")
                # Fallback: try to kill the process directly
                try:
                    os.kill(pid, signal.SIGTERM)
                    time.sleep(1)
                    os.kill(pid, signal.SIGKILL)
                except:
                    pass
                
        except Exception as e:
            print(f"Error in _kill_process_group for {pid}: {e}")
    
    def get_running_count(self):
        """Get number of currently running jobs"""
        with self.lock:
            return len(self.running_processes)
    
    def get_running_route_ids(self):
        """Get list of route IDs that are currently running"""
        with self.lock:
            return list(self.running_processes.keys())
    
    def cleanup_all(self):
        """Clean up all running processes"""
        print("Cleaning up all running processes...")
        
        with self.lock:
            for route_id, proc_info in self.running_processes.items():
                try:
                    print(f"Killing process for route {route_id} (PID: {proc_info['process'].pid})")
                    self._kill_process_group(proc_info['process'].pid)
                    self.port_manager.release_ports(proc_info['ports'])
                    self.gpu_manager.release_gpu(proc_info['gpu_id'])
                except Exception as e:
                    print(f"Error cleaning up route {route_id}: {e}")
            
            self.running_processes.clear()
        
        # Additional cleanup: only kill CARLA processes from our port ranges
        try:
            print("Killing CARLA processes from our allocated port ranges...")
            # Only kill CARLA processes using ports from our ranges
            world_port_range = "50000-54999"
            tm_port_range = "55000-59999"
            
            # More targeted cleanup - only processes using our port ranges
            subprocess.run(f"pkill -f 'CarlaUE4.*-world-port=5[0-4][0-9][0-9][0-9]'", shell=True, timeout=10)
            subprocess.run(f"pkill -f 'CarlaUE4.*-carla-rpc-port=5[0-4][0-9][0-9][0-9]'", shell=True, timeout=10)
            
            # Kill leaderboard evaluators (but NOT our main script)
            subprocess.run("pkill -f 'python.*leaderboard_evaluator.py'", shell=True, timeout=5)
            time.sleep(2)
        except Exception as e:
            print(f"Error in additional cleanup: {e}")
        
        print("Process cleanup completed")
    
    def get_gpu_status(self):
        """Get current GPU status"""
        return self.gpu_manager.get_gpu_utilization()
    
    def monitor_and_kill_dead_jobs(self, logger):
        """Monitor log files and kill jobs with critical errors (equivalent to kill_dead_jobs in LSF version)"""
        killed_jobs = []
        
        with self.lock:
            for route_id, proc_info in list(self.running_processes.items()):
                process = proc_info['process']
                job = proc_info['job']
                
                # Skip if process is already finished
                if process.poll() is not None:
                    continue
                
                # Check log file for errors - use timestamped log file if available
                log_file = job.get('actual_log_file', job['log_file'])
                if not os.path.exists(log_file):
                    continue
                
                try:
                    with open(log_file, 'r') as f:
                        lines = f.readlines()
                    
                    if len(lines) == 0:
                        continue
                    
                    # Check for critical errors (same patterns as original LSF script)
                    kill_reason = ""
                    
                    if any(["Watchdog exception" in line for line in lines]):
                        kill_reason = "Watchdog exception"
                    elif "Engine crash handling finished; re-raising signal 11 for the default handler. Good bye.\n" in lines:
                        kill_reason = "Re-raising signal 11"
                    elif "\x1b[91mStopping the route, the agent has crashed:\n" in lines:
                        kill_reason = "Agent crashed"
                    elif any(["while waiting for the simulator, make sure the simulator is ready and connected" in line for line in lines]):
                        kill_reason = "Time out waiting for simulator"
                    elif any(["sensor took too long to send their data" in line for line in lines]):
                        kill_reason = "Sensor timeout"
                    elif any(["CARLA has crashed" in line for line in lines]):
                        kill_reason = "CARLA crashed"
                    elif any(["Connection refused" in line for line in lines]):
                        kill_reason = "Connection refused"
                    elif any(["Failed to connect to CARLA" in line for line in lines]):
                        kill_reason = "Failed to connect to CARLA"
                    elif any(["Segmentation fault" in line for line in lines]):
                        kill_reason = "Segmentation fault"
                    elif any(["Address already in use" in line for line in lines]):
                        kill_reason = "Port already in use"
                    elif any(["CUDA out of memory" in line for line in lines]):
                        kill_reason = "GPU out of memory"
                    elif any(["RuntimeError: CUDA error" in line for line in lines]):
                        kill_reason = "CUDA runtime error"
                    elif any(["torch.cuda.OutOfMemoryError" in line for line in lines]):
                        kill_reason = "PyTorch GPU out of memory"
                    
                    if kill_reason:
                        logger.track_route_kill(route_id, process.pid, kill_reason)
                        logger.log(f"Killing route {route_id} due to: {kill_reason}")
                        
                        # If it's a GPU-related error, mark the GPU as failed for this route
                        current_gpu = proc_info['gpu_id']
                        current_job = proc_info['job']
                        
                        # Always decrement tries when a job is killed due to errors
                        current_job['tries'] -= 1
                        attempt_info = f"(attempt {current_job.get('total_attempts', 0)}/{current_job.get('max_total_attempts', current_job['total_tries'] * 3)})"
                        logger.log(f"🔻 Decremented tries for route {route_id} due to {kill_reason}, tries remaining: {current_job['tries']} {attempt_info}")
                        
                        # If it's a GPU-related error, mark the GPU as failed for this route
                        if any(gpu_error in kill_reason.lower() for gpu_error in ['gpu', 'cuda', 'memory']):
                            if 'failed_gpus' not in current_job:
                                current_job['failed_gpus'] = set()
                            current_job['failed_gpus'].add(current_gpu)
                            logger.log(f"🚫 Marked GPU {current_gpu} as failed for route {route_id} due to {kill_reason}")
                        
                        self._kill_process_group(process.pid)
                        self.port_manager.release_ports(proc_info['ports'])
                        self.gpu_manager.release_gpu(proc_info['gpu_id'])
                        killed_jobs.append(route_id)
                        del self.running_processes[route_id]
                        time.sleep(2)  # Brief pause between kills
                
                except Exception as e:
                    logger.log(f"Warning: Could not monitor log file for route {route_id}: {e}")
        
        if killed_jobs:
            logger.log(f"❌ Killed dead jobs for routes: {killed_jobs}")
        
        return killed_jobs

class PortManager:
    """Manages port allocation for CARLA instances"""
    
    def __init__(self):
        self.world_ports = set(range(50000, 55000, 50))
        self.tm_ports = set(range(55000, 60000, 50))
        self.allocated_ports = set()
        self.lock = threading.Lock()
    
    def allocate_ports(self):
        """Allocate ports for a new CARLA instance"""
        with self.lock:
            available_world = self.world_ports - self.allocated_ports
            available_tm = self.tm_ports - self.allocated_ports
            
            if not available_world or not available_tm:
                return None
            
            world_port = next(iter(available_world))
            tm_port = next(iter(available_tm))
            
            self.allocated_ports.add(world_port)
            self.allocated_ports.add(tm_port)
            
            return {
                'world_port': world_port,
                'tm_port': tm_port
            }
    
    def release_ports(self, ports):
        """Release allocated ports"""
        with self.lock:
            self.allocated_ports.discard(ports['world_port'])
            self.allocated_ports.discard(ports['tm_port'])

def filter_completed_jobs(jobs, logger=None):
    """Filter completed jobs, keep failed jobs to resubmit"""
    filtered_jobs = []
    completed_jobs = []
    failed_jobs = []
    
    # Get currently running route IDs to preserve them in the queue
    currently_running_routes = set()
    if hasattr(filter_completed_jobs, '_process_manager'):
        currently_running_routes = set(filter_completed_jobs._process_manager.get_running_route_ids())
    
    for job in jobs:
        route_id = job["route_id"]
        
        # If job is currently running, keep it in the queue
        if route_id in currently_running_routes:
            filtered_jobs.append(job)
            continue
        
        result_file = job["result_file"]
        
        if os.path.exists(result_file):
            try:
                with open(result_file, "r") as f:
                    evaluation_data = ujson.load(f)
            except:
                if job["tries"] > 0:
                    filtered_jobs.append(job)
                    failed_jobs.append(route_id)
                continue

            progress = evaluation_data['_checkpoint']['progress']
            
            need_to_resubmit = False
            if len(progress) < 2 or progress[0] < progress[1]:
                need_to_resubmit = True
            else:
                for record in evaluation_data['_checkpoint']['records']:
                    if record['status'] in [
                        'Failed - Agent couldn\'t be set up',
                        'Failed',
                        'Failed - Simulation crashed',
                        'Failed - Agent crashed'
                    ]:
                        need_to_resubmit = True

            if need_to_resubmit and job["tries"] > 0:
                filtered_jobs.append(job)
                failed_jobs.append(route_id)
            elif need_to_resubmit and job["tries"] <= 0:
                if logger:
                    logger.track_route_failed(route_id)
            else:
                # Route completed successfully - don't add to filtered_jobs (will be skipped)
                completed_jobs.append(route_id)
                if logger:
                    logger.track_route_complete(route_id)
        elif job["tries"] > 0:
            filtered_jobs.append(job)
            failed_jobs.append(route_id)
        else:
            # Job has no tries left and no result file - mark as failed
            if logger:
                logger.track_route_failed(route_id)
            # Don't add to filtered_jobs since it has no tries left
    
    # Print summary like in LSF version
    if completed_jobs:
        completed_routes = sorted([int(r) for r in completed_jobs])
        print(f"✅ Skipping {len(completed_jobs)} already completed routes: {completed_routes}")
    
    return filtered_jobs

def setup_signal_handlers(process_manager):
    """Setup signal handlers for graceful shutdown"""
    def signal_handler(signum, frame):
        signal_name = "SIGINT" if signum == signal.SIGINT else "SIGTERM"
        print(f"\nReceived {signal_name} signal. Performing graceful shutdown...")
        process_manager.cleanup_all()
        print("Graceful shutdown completed")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Start SimLingo CARLA leaderboard local evaluation')
    parser.add_argument('--repo_path', type=str, 
                       default="/home/hin4sgh/simlingo_vlx", help='Path to the repository')
    parser.add_argument('--username', type=str, 
                       default="hin4sgh", help='Username for evaluation')
    parser.add_argument('--agent', type=str, 
                       default="simlingo", help='Agent name')
    parser.add_argument('--model_checkpoint', type=str, 
                       default="models", help='Path to model checkpoint (relative to repo_path)')
    parser.add_argument('--benchmark', type=str, 
                       default="bench2drive", help='Benchmark name')
    parser.add_argument('--route_path', type=str, 
                       default="leaderboard/data/bench2drive_split", help='Path to route files (relative to repo_path)')
    parser.add_argument('--seeds', type=int, nargs='+', 
                       default=[1,2,3], help='List of seeds to run')
    parser.add_argument('--tries', type=int, 
                       default=2, help='Number of retry attempts')
    parser.add_argument('--out_root', type=str, 
                       default="eval_results/Bench2Drive", help='Output root directory (relative to repo_path)')
    parser.add_argument('--carla_root', type=str, 
                       default="~/software/carla0915", help='Path to CARLA installation')
    parser.add_argument('--agent_file', type=str, 
                       default="team_code/agent_simlingo.py", help='Path to agent file (relative to repo_path)')
    parser.add_argument('--max_parallel_jobs', type=int, 
                       default=4, help='Maximum number of parallel jobs')
    parser.add_argument('--only_test_failed', type=str, 
                       default="True", help='Only test on failed / imperfect routes')
    parser.add_argument('--gpu_ids', type=str, 
                       default="", help='Comma-separated list of GPU IDs to use (e.g., "0,1,2"). Empty means auto-detect all available GPUs.')
    args = parser.parse_args()
    
    # Initialize logger
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file_path = f"auto_eval_local_log_{timestamp}.log"
    logger = EvalLogger(log_file_path)
    
    # Build full paths
    PATH_TO_REPO = args.repo_path
    
    if not os.path.isabs(args.model_checkpoint):
        checkpoint_path = os.path.join(PATH_TO_REPO, args.model_checkpoint)
    else:
        checkpoint_path = args.model_checkpoint
        
    if not os.path.isabs(args.route_path):
        route_path = os.path.join(PATH_TO_REPO, args.route_path)
    else:
        route_path = args.route_path
        
    if not os.path.isabs(args.out_root):
        out_root = os.path.join(PATH_TO_REPO, args.out_root)
    else:
        out_root = args.out_root
        
    if not os.path.isabs(args.agent_file):
        agent_file = os.path.join(PATH_TO_REPO, args.agent_file)
    else:
        agent_file = args.agent_file
    
    # Configuration
    config = {
        "agent": args.agent,
        "model_checkpoint": checkpoint_path,
        "benchmark": args.benchmark,
        "route_path": route_path,
        "seeds": args.seeds,
        "tries": args.tries,
        "out_root": out_root,
        "carla_root": args.carla_root,
        "repo_root": PATH_TO_REPO,
        "agent_file": agent_file,
        "username": args.username
    }
    
    # Define failed routes (same as original script)
    failed_routes_id = [169, 160, 161, 216, 3, 219, 4, 93, 105, 209, 194, 196, 95, 135, 22, 213, 197, 
                       214, 94, 172, 16, 6, 84, 112, 65, 13, 155, 131, 30, 104, 199, 218, 201, 200, 11, 
                       103, 2, 107, 129, 121, 148, 34, 12, 45, 118, 47, 76, 68, 66, 21, 97, 183, 59, 98, 
                       69, 167, 67, 174, 203, 181, 74, 140, 136]
    
    # Build job queue
    job_queue = []
    
    logger.log("======= Routes to be evaluated ========")
    if args.only_test_failed == "True":
        logger.log(f'*** Only eval {len(failed_routes_id)} failed routes: {failed_routes_id} ***')
        fill_zeros = 2
        routes = [f"bench2drive_{str(route_id).zfill(fill_zeros)}.xml" for route_id in failed_routes_id]
    elif args.only_test_failed == "False":
        routes = [x for x in os.listdir(route_path) if x.endswith(".xml")]
        logger.log(f'*** Eval all {len(routes)} routes ***')
    routes = routes[:1]
    logger.log("==========================================")
    
    fill_zeros = 3 if config["benchmark"] == "bench2drive" else 2
    
    for seed in config["seeds"]:
        seed = str(seed)
        
        base_dir = os.path.join(config["out_root"], config["agent"], config["benchmark"], seed)
        os.makedirs(os.path.join(base_dir, "res"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "logs"), exist_ok=True)
        
        for route in routes:
            route_id = route.split("_")[-1][:-4].zfill(fill_zeros)
            route_full_path = os.path.join(route_path, route)
            
            viz_path = os.path.join(base_dir, "viz", route_id)
            os.makedirs(viz_path, exist_ok=True)
            
            result_file = os.path.join(base_dir, "res", f"{route_id}_res.json")
            log_file = os.path.join(base_dir, "logs", f"{route_id}_out.log")
            err_file = os.path.join(base_dir, "logs", f"{route_id}_err.log")
            
            job = {
                "cfg": config,
                "route": route_full_path,
                "route_id": route_id,
                "seed": seed,
                "viz_path": viz_path,
                "result_file": result_file,
                "log_file": log_file,
                "err_file": err_file,
                "tries": config["tries"],
                "total_tries": config["tries"],
                "total_attempts": 0,  # Track total attempts to prevent infinite loops
                "max_total_attempts": config["tries"] * 3  # Maximum attempts across all GPUs
            }
            
            job_queue.append(job)
    
    # Parse GPU IDs if specified
    specified_gpus = None
    if args.gpu_ids.strip():
        try:
            specified_gpus = [int(gpu_id.strip()) for gpu_id in args.gpu_ids.split(',')]
            logger.log(f"Using specified GPUs: {specified_gpus}")
        except ValueError as e:
            logger.log(f"Error parsing GPU IDs '{args.gpu_ids}': {e}")
            logger.log("GPU IDs should be comma-separated integers (e.g., '0,1,2')")
            sys.exit(1)
    
    # Filter out already completed jobs before starting
    logger.log("======= Checking for already completed routes =======")
    initial_job_count = len(job_queue)
    remaining_routes_before = sorted([int(j["route_id"]) for j in job_queue])
    job_queue = filter_completed_jobs(job_queue, logger)
    remaining_routes_after = sorted([int(j["route_id"]) for j in job_queue])
    
    if len(job_queue) < initial_job_count:
        skipped_count = initial_job_count - len(job_queue)
        logger.log(f"Filtered out {skipped_count} already completed routes. {len(job_queue)} routes remaining to evaluate.")
        logger.log(f"Routes still need evaluation: {remaining_routes_after}")
    else:
        logger.log(f"No previously completed routes found. All {len(job_queue)} routes will be evaluated.")
        logger.log(f"Routes to evaluate: {remaining_routes_after}")
    logger.log("=" * 50)
    
    # Initialize process manager
    process_manager = ProcessManager(args.max_parallel_jobs, specified_gpus)
    setup_signal_handlers(process_manager)
    
    # Create a process tracking file for bash script cleanup
    process_tracking_file = f"/tmp/simlingo_eval_{os.getpid()}_processes.txt"
    
    def cleanup_tracking_file():
        try:
            if os.path.exists(process_tracking_file):
                os.remove(process_tracking_file)
        except:
            pass
    
    # Ensure tracking file is cleaned up on exit
    import atexit
    atexit.register(cleanup_tracking_file)
    
    # Main evaluation loop
    initial_jobs = initial_job_count  # Use initial count for progress tracking
    jobs = len(job_queue)
    progress = tqdm(total=initial_jobs)
    # Update progress for already completed jobs
    progress.update(initial_jobs - jobs)
    
    # Check if all routes are already completed
    if len(job_queue) == 0:
        logger.log("🎉 All routes are already completed! No evaluation needed.")
        logger.generate_summary()
        print("🎉 All routes already completed!")
        sys.exit(0)
    
    try:
        while job_queue:
            # Monitor and kill jobs with critical errors (equivalent to kill_dead_jobs in LSF version)
            process_manager.monitor_and_kill_dead_jobs(logger)
            
            # Check and cleanup completed jobs
            completed_jobs = process_manager.check_and_cleanup_jobs(logger)
            
            # Process completed jobs
            for route_id, job, return_code in completed_jobs:
                if return_code == 0:
                    # Success - clear any failed GPU tracking for this route
                    if 'failed_gpus' in job:
                        logger.log(f"Route {route_id} completed successfully, clearing failed GPU list: {job['failed_gpus']}")
                        job['failed_gpus'].clear()
                else:
                    # Failed - but tries may have already been decremented in monitoring/timeout code
                    # Only decrement tries if they haven't been decremented yet (return_code > 0 means normal process exit)
                    if return_code > 0:  # Normal process exit with error code
                        job["tries"] -= 1
                        logger.log(f"Route {route_id} exited with code {return_code}, decremented tries to {job['tries']}")
                    # For return_code < 0 (killed by timeout/monitoring), tries were already decremented
                    
                    if job["tries"] > 0:
                        # Clean up viz path for retry
                        if os.path.exists(job["viz_path"]):
                            shutil.rmtree(job["viz_path"])
                        os.makedirs(job["viz_path"], exist_ok=True)
                        
                        # Log failed GPU info for debugging
                        if 'failed_gpus' in job and job['failed_gpus']:
                            logger.log(f"Route {route_id} failed (tries left: {job['tries']}), will avoid GPUs: {job['failed_gpus']}")
                    else:
                        # No more tries - clear failed GPU tracking
                        if 'failed_gpus' in job:
                            logger.log(f"Route {route_id} exhausted all tries, clearing failed GPU list: {job['failed_gpus']}")
                            job['failed_gpus'].clear()
            
            # Filter completed jobs
            old_count = len(job_queue)
            # Pass process_manager to filter function for running route awareness
            filter_completed_jobs._process_manager = process_manager
            job_queue = filter_completed_jobs(job_queue, logger)
            progress.update(old_count - len(job_queue))
            
            # Get currently running route IDs to avoid starting them again
            currently_running_routes = set(process_manager.get_running_route_ids())
            
            # Start new jobs if possible
            jobs_started = 0
            available_jobs = [j for j in job_queue if j["tries"] > 0 and j["route_id"] not in currently_running_routes]
            
            if len(available_jobs) > 0 and process_manager.can_start_new_job():
                # Check GPU availability before attempting to start jobs
                gpu_status = process_manager.get_gpu_status()
                available_gpu_count = 0
                total_available_gpus = []
                
                for gpu_id in process_manager.gpu_manager.available_gpus:
                    if gpu_id not in process_manager.gpu_manager.allocated_gpus:
                        if gpu_id in gpu_status:
                            stats = gpu_status[gpu_id]
                            if stats['gpu_util'] < 80 and stats['mem_free'] > 4000:
                                available_gpu_count += 1
                                total_available_gpus.append(gpu_id)
                        else:
                            available_gpu_count += 1
                            total_available_gpus.append(gpu_id)
                
                # Check which jobs have GPU restrictions
                jobs_with_gpu_restrictions = []
                for job in available_jobs[:5]:  # Show first 5 jobs
                    if 'failed_gpus' in job and job['failed_gpus']:
                        available_for_job = [g for g in total_available_gpus if g not in job['failed_gpus']]
                        jobs_with_gpu_restrictions.append(f"Route {job['route_id']} (avoiding GPUs {list(job['failed_gpus'])}, can use {available_for_job})")
                
                if available_gpu_count > 0:
                    restriction_info = f", GPU restrictions: {jobs_with_gpu_restrictions[:3]}" if jobs_with_gpu_restrictions else ""
                    logger.log(f"Attempting to start new jobs. Currently running routes: {sorted([int(r) for r in currently_running_routes])}, Available jobs: {sorted([int(j['route_id']) for j in available_jobs])}, Available GPUs: {total_available_gpus}{restriction_info}")
                else:
                    # No GPUs available, wait for next iteration
                    pass
            
            for job in available_jobs:
                # Check if we can still start jobs (both process slots and GPU availability)
                if not process_manager.can_start_new_job():
                    break
                
                # Attempt to start the job
                job_started = process_manager.start_job(job, logger)
                if job_started:
                    jobs_started += 1
                    currently_running_routes.add(job["route_id"])  # Track this job as running
                    time.sleep(2)  # Small delay between starting jobs
                else:
                    # If we failed to start a job (likely due to no available GPUs), 
                    # wait a bit and then break to avoid rapid retry loops
                    logger.log(f"Failed to start job for route {job['route_id']}, likely no GPUs available")
                    time.sleep(5)
                    break
            
            if jobs_started > 0:
                remaining_routes = [int(j["route_id"]) for j in job_queue if j["tries"] > 0]
                running_routes = sorted([int(rid) for rid in process_manager.get_running_route_ids()])
                gpu_status = process_manager.get_gpu_status()
                gpu_info = []
                for gpu_id, stats in gpu_status.items():
                    if gpu_id in process_manager.gpu_manager.available_gpus:
                        if gpu_id in process_manager.gpu_manager.allocated_gpus:
                            gpu_info.append(f"GPU{gpu_id}:BUSY({stats['gpu_util']}%)")
                        else:
                            gpu_info.append(f"GPU{gpu_id}:FREE")
                gpu_status_str = " ".join(gpu_info) if gpu_info else "No GPU info"
                print(f'Started {jobs_started} new jobs. Running: {process_manager.get_running_count()}/{args.max_parallel_jobs} (routes: {running_routes}). Remaining: {len(remaining_routes)} routes. GPUs: {gpu_status_str}')
            
            # Sleep before next iteration
            time.sleep(10)
            
            # Additional monitoring check every few iterations
            if hasattr(process_manager, '_monitoring_counter'):
                process_manager._monitoring_counter += 1
            else:
                process_manager._monitoring_counter = 1
            
            # Do extra monitoring every 3 iterations (every ~30 seconds)
            if process_manager._monitoring_counter % 3 == 0:
                process_manager.monitor_and_kill_dead_jobs(logger)
                
                # Refresh GPU availability every 3 iterations
                process_manager.gpu_manager.refresh_available_gpus()
                
                # Periodic status report every 6 iterations (every ~60 seconds)
                if process_manager._monitoring_counter % 6 == 0:
                    running_routes = sorted([int(r) for r in process_manager.get_running_route_ids()])
                    pending_routes = sorted([int(j["route_id"]) for j in job_queue if j["tries"] > 0 and j["route_id"] not in currently_running_routes])
                    
                    # Get detailed GPU status
                    gpu_status = process_manager.get_gpu_status()
                    gpu_summary = []
                    for gpu_id in process_manager.gpu_manager.available_gpus:
                        if gpu_id in gpu_status:
                            stats = gpu_status[gpu_id]
                            allocated = "ALLOCATED" if gpu_id in process_manager.gpu_manager.allocated_gpus else "FREE"
                            gpu_summary.append(f"GPU{gpu_id}:{allocated}({stats['gpu_util']}%,{stats['mem_free']}MB)")
                        else:
                            allocated = "ALLOCATED" if gpu_id in process_manager.gpu_manager.allocated_gpus else "FREE"
                            gpu_summary.append(f"GPU{gpu_id}:{allocated}")
                    
                    # Count jobs with GPU restrictions
                    jobs_with_restrictions = sum(1 for j in job_queue if 'failed_gpus' in j and j['failed_gpus'])
                    
                    logger.log(f"Status: Running {len(running_routes)} routes: {running_routes}, Pending {len(pending_routes)} routes: {pending_routes[:10]}{'...' if len(pending_routes) > 10 else ''}")
                    logger.log(f"GPU Status: {' | '.join(gpu_summary)}")
                    if jobs_with_restrictions > 0:
                        logger.log(f"Routes with GPU restrictions: {jobs_with_restrictions}")
                
                # Clear failed GPU lists every 18 iterations (every ~3 minutes) to prevent permanent blacklisting
                if process_manager._monitoring_counter % 18 == 0:
                    cleared_routes = []
                    for job in job_queue:
                        if 'failed_gpus' in job and job['failed_gpus']:
                            cleared_routes.append(job['route_id'])
                            job['failed_gpus'].clear()
                    
                    if cleared_routes:
                        logger.log(f"Periodic cleanup: Cleared GPU restrictions for routes: {sorted([int(r) for r in cleared_routes])}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user. Cleaning up...")
        process_manager.cleanup_all()
    
    # Generate final summary
    logger.generate_summary()
    print("🎉 All jobs completed!")
