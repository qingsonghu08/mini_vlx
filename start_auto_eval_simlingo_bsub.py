# %%
import os
import subprocess
import time
import ujson
import shutil
from tqdm.autonotebook import tqdm
from datetime import datetime
import json

# %%
class EvalLogger:
    """Logger for tracking evaluation progress and results"""
    
    def __init__(self, log_file_path):
        self.log_file_path = log_file_path
        self.route_tracking = {}  # Track each route's status
        self.start_time = datetime.now()
        
        # Create log file and write header
        with open(self.log_file_path, 'w', encoding='utf-8') as f:
            f.write(f"=== SimLingo Auto Evaluation Log ===\n")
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
    
    def track_route_submit(self, route_id, job_id, tries_left, total_tries, log_file):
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
            'job_id': job_id,
            'tries_left': tries_left
        })
        
        current_try = total_tries - tries_left 
        self.log(f"🚀 Submit .bsub job for ROUTE {route_id}, tries: {current_try}/{total_tries}, JOB ID: {job_id}, 📝: {log_file}")
    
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
    
    def track_route_kill(self, route_id, job_id, reason=""):
        """Track when a route job is killed"""
        if route_id not in self.route_tracking:
            self.route_tracking[route_id] = {
                'submissions': [],
                'completions': [],
                'kills': [],
                'final_status': 'unknown'
            }
        
        self.route_tracking[route_id]['kills'].append({
            'time': datetime.now(),
            'job_id': job_id,
            'reason': reason
        })
        
        if reason:
            self.log(f"❌ Route {route_id} job {job_id} killed, due to {reason}")
        else:
            self.log(f"❌ Route {route_id} job {job_id} killed")
    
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

# %%
def get_num_jobs(job_name, username):
    """get current user's running jobs and max parallel jobs"""
    try:
        num_running_jobs = int(
            subprocess.check_output(
                f"bjobs -u {username} -J {job_name} | grep -c 'RUN'",
                shell=True,
            ).decode('utf-8').replace('\n', ''))
    except:
        num_running_jobs = 0
    
    try:
        with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
            max_num_parallel_jobs = int(f.read())
    except:
        max_num_parallel_jobs = 1

    return num_running_jobs, max_num_parallel_jobs

# %%
def generate_bsub_file_bench2drive(job, port, tm_port, queue_name, base_dir, compute_node):
    """generate BSUB script for Bench2Drive"""
    cfg = job["cfg"]
    route = job["route"]
    route_id = job["route_id"]
    seed = job["seed"]
    viz_path = job["viz_path"]
    result_file = job["result_file"]
    # log_file = job["log_file"]
    # err_file = job["err_file"]
    log_name = os.path.join(base_dir, "out", f"{route_id}_out.%J.stdout")
    err_name = os.path.join(base_dir, "err", f"{route_id}_err.%J.stderr")
    job_file = job["job_file"]

    with open(job_file, 'w', encoding='utf-8') as rsh:
        rsh.write(f'''#!/bin/bash
#BSUB -J AUTO_{cfg["agent"]}_{seed}_{cfg["benchmark"]}_{route_id}
#BSUB -o {log_name}
#BSUB -e {err_name}
#BSUB -n 4
#BSUB -M 8000
#BSUB -W 3:00
#BSUB -gpu "num=1:aff=no"
#BSUB -q batch_a100
##BSUB -q batch_h200
##BSUB -U rsv_cr_h100
##BSUB -U resv_cr_tfx_h200
##BSUB -m rng-dl01-{compute_node}

echo JOB ID $LSB_JOBID

conda activate simlingo
cd {cfg["repo_root"]}

export CARLA_ROOT={cfg["carla_root"]}
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:{cfg["carla_root"]}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/leaderboard
export PYTHONPATH=$PYTHONPATH:{cfg["repo_root"]}/Bench2Drive/scenario_runner
export SCENARIO_RUNNER_ROOT={cfg["repo_root"]}/Bench2Drive/scenario_runner

export SAVE_PATH={viz_path}

python -u {cfg["repo_root"]}/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py --routes={route} \\
--repetitions=1 \\
--track=SENSORS \\
--checkpoint={result_file} \\
--timeout=600 \\
--agent={cfg["agent_file"]} \\
--agent-config={cfg["model_checkpoint"]} \\
--traffic-manager-seed={seed} \\
--port={port} \\
--traffic-manager-port={tm_port}
''')

# %%
def get_running_jobs():
    """get current user's running jobs"""
    try:
        running_jobs = subprocess.check_output('bjobs -u $USER -w', shell=True).decode('utf-8').splitlines()
        job_ids = []
        for line in running_jobs[1:]:
            parts = line.strip().split()
            if len(parts) >= 3:  # job_id, user, status, queue, host, job_name
                job_id = parts[0]
                status = parts[2]
                if status == 'RUN':  # Only include actually running jobs
                    job_ids.append(job_id)
        return set(job_ids)
    except:
        return set()

def get_all_jobs():
    """get all current user's jobs (RUN, PEND, SUSP, etc.)"""
    try:
        all_jobs = subprocess.check_output('bjobs -u $USER -w', shell=True).decode('utf-8').splitlines()
        job_ids = []
        for line in all_jobs[1:]:
            parts = line.strip().split()
            if len(parts) >= 1:
                job_ids.append(parts[0])
        return set(job_ids)
    except:
        return set()

# %%
def filter_completed(jobs, logger=None):
    """filter completed jobs, keep failed jobs to resubmit"""
    filtered_jobs = []
    completed_jobs = []
    failed_jobs = []

    running_jobs = get_running_jobs()
    for job in jobs:

        # If job is running we keep it in list (other function does killing)
        if "job_id" in job:
           if job["job_id"] in running_jobs:
              filtered_jobs.append(job)
              continue

        # Keep failed jobs to resubmit
        result_file = job["result_file"]
        if os.path.exists(result_file):
            try:
                with open(result_file, "r") as f:
                    evaluation_data = ujson.load(f)
            except:
                if job["tries"] > 0:
                    filtered_jobs.append(job)
                    failed_jobs.append(job["route_id"])
                    continue

            progress = evaluation_data['_checkpoint']['progress']

            need_to_resubmit = False
            if len(progress) < 2 or progress[0] < progress[1]:
                need_to_resubmit = True
            else:
                for record in evaluation_data['_checkpoint']['records']:
                    if record['status'] == 'Failed - Agent couldn\'t be set up':
                        need_to_resubmit = True
                    elif record['status'] == 'Failed':
                        need_to_resubmit = True
                    elif record['status'] == 'Failed - Simulation crashed':
                        need_to_resubmit = True
                    elif record['status'] == 'Failed - Agent crashed':
                        need_to_resubmit = True

            if need_to_resubmit and job["tries"] > 0:
                filtered_jobs.append(job)
                failed_jobs.append(job["route_id"])
            elif need_to_resubmit and job["tries"] <= 0:
                if logger:
                    logger.track_route_failed(job["route_id"])
                continue
            else:
                completed_jobs.append(job["route_id"])
                if logger:
                    logger.track_route_complete(job["route_id"])
        # Results file doesnt exist
        elif job["tries"] > 0:
            filtered_jobs.append(job)
            failed_jobs.append(job["route_id"])
        else:
            # Job has no tries left and no result file - mark as failed
            if logger:
                logger.track_route_failed(job["route_id"])
            # Don't add to filtered_jobs since it has no tries left
    
    if completed_jobs:
        print(f"✅ Completed jobs for routes: {completed_jobs} ")
    # if failed_jobs:
    #     print(f"⚠️ Pending routes in queue: {failed_jobs} ") # failed_jobs: routes that are in queue but not running
    
    return filtered_jobs

# %%
def kill_dead_jobs(jobs, logger=None):
    """detect and kill dead jobs"""
    running_jobs = get_running_jobs()
    killed_jobs = []

    for job in jobs:

        if "job_id" in job:
            job_id = job["job_id"]
            # Use the actual log file path that includes job_id
            log = job["log_file"]
        else:
            # # Fallback: try to get job_id from log file (for backward compatibility)
            # if os.path.exists(job["log_file"]):
            #     with open(job["log_file"], "r") as f:
            #         job_id = f.readline().strip().replace("JOB ID ", "")
            #     log = job["log_file"]
            # else:
            #     continue
            continue

        if job_id not in running_jobs:
            continue

        if not os.path.exists(log):
            continue

        with open(log) as f:
            lines = f.readlines()
        if len(lines)==0:
            continue

        # TODO check error info in log, error info maybe different from SLURM output
        kill_reason = ""
        if any(["Watchdog exception" in line for line in lines]):
            kill_reason = "Watchdog exception"
        elif "Engine crash handling finished; re-raising signal 11 for the default handler. Good bye.\n" in lines:
            kill_reason = "Re-raising signal 11"
        elif "\x1b[91mStopping the route, the agent has crashed:\n" in lines:
            kill_reason = "Agent crashed"
        elif "while waiting for the simulator, make sure the simulator is ready and connected" in lines:
            kill_reason = "Time out waiting for simulator"
        elif "sensor took too long to send their data" in lines:
            kill_reason = "Sensor timeout"
            
        if kill_reason:
            subprocess.Popen(f"bkill {job_id}", shell=True)
            killed_jobs.append(job["route_id"])
            if logger:
                logger.track_route_kill(job["route_id"], job_id, kill_reason)
            time.sleep(20)
    
    if killed_jobs:
        print(f"❌ Killed dead jobs for routes: {killed_jobs} ")

# %%
def get_job_status(job_id):
    """get job status"""
    try:
        status = subprocess.check_output(f"bjobs {job_id}", shell=True).decode('utf-8').splitlines()
        if len(status) > 1:
            # parse status line, get job status
            status_line = status[1]
            parts = status_line.strip().split()
            if len(parts) >= 3:
                return parts[2]  # status is usually in the third column
    except:
        pass
    return "UNKNOWN"

# %%
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Start SimLingo CARLA leaderboard auto evaluation')
    parser.add_argument('--repo_path', type=str, 
                       default="/home/yli6sgh/projects/simlingo_vlx",help='Path to the repository')
    parser.add_argument('--username', type=str, 
                       default="yli6sgh",help='Username for job submission')
    parser.add_argument('--agent', type=str, 
                       default="simlingo",help='Agent name')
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
                       default="~/software/carla0915",help='Path to CARLA installation')
    parser.add_argument('--agent_file', type=str, 
                       default="team_code/agent_simlingo.py", help='Path to agent file (relative to repo_path)')
    parser.add_argument('--max_parallel_jobs', type=int, 
                       default=3, help='Maximum number of parallel jobs')
    parser.add_argument('--compute_node', type=str, 
                       default="w091", help='Compute node name for LSF jobs')
    parser.add_argument('--only_test_failed', type=str, 
                       default="True", help='Only test on failed / imperfect routes')
    args = parser.parse_args()
    
    # Initialize logger
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file_path = f"auto_eval_log_{timestamp}.log"
    logger = EvalLogger(log_file_path)
    
    # build full path
    PATH_TO_REPO = args.repo_path
    USER_NAME = args.username
    
    # make sure path exists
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
    
    # write to max_num_jobs.txt
    with open('max_num_jobs.txt', 'w') as f:
        f.write(str(args.max_parallel_jobs))
    
    configs = [
        {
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
        "team_code": "team_code",
        "agent_config": "not_used",
        "username": USER_NAME
        }
        ]

    #easy=[0, 5, 7, 8, 9, 14, 15, 20, 23, 24, 26, 27, 28, 29, 31, 35, 37, 40, 41, 42, 44, 45, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62, 63, 64, 71, 72, 73, 77, 78, 79, 80, 81, 82, 83, 87, 91, 92, 96, 99, 100, 102, 106, 108, 109, 113, 114, 115, 116, 119, 120, 122, 123, 124, 125, 126, 127, 132, 133, 134, 141, 142, 145, 146, 147, 148, 149, 150, 152, 153, 154, 157, 158, 159, 163, 164, 168, 171, 173, 176, 177, 178, 179, 180, 182, 184, 186, 187, 188, 190, 191, 192, 193, 195, 202, 207, 211, 212, 213]
    #failed_routes_id=[1, 2, 3, 4, 6, 10, 11, 12, 13, 16, 17, 18, 19, 21, 22, 25, 30, 32, 33, 34, 36, 38, 39, 43, 47, 59, 65, 66, 67, 68, 69, 70, 74, 75, 76, 84, 85, 86, 88, 89, 90, 93, 94, 95, 97, 98, 101, 103, 104, 105, 107, 110, 111, 112, 117, 118, 121, 128, 129, 130, 131, 135, 136, 137, 138, 139, 140, 143, 144, 151, 155, 156, 160, 161, 162, 165, 166, 167, 169, 170, 172, 174, 175, 181, 183, 185, 189, 194, 196, 197, 198, 199, 200, 201, 203, 204, 205, 206, 208, 209, 210, 214, 215, 216, 217, 218, 219]
    
    # core case
    # failed_routes_id = [174,33,200,4,160,80,57,146,111,158,180,164,96,131,137,142,81,135,22,216,10,84,44,47,177,169,151,157,183,205,117,219,107,199,39,206,29,60,181,98,74,110,88,66]
    
    # failed_routes_id = [0, 1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 38, 41, 43, 44, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56, 57, 58, 59, 60, 61, 64, 65, 66, 67, 68, 69, 70, 71, 72, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 100, 101, 102, 103, 104, 106, 107, 108, 109, 111, 112, 113, 114, 115, 118, 119, 120, 121, 122, 125, 126, 127, 128, 129, 130, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 145, 146, 149, 151, 152, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 175, 176, 178, 179, 181, 182, 184, 185, 186, 187, 188, 189, 190, 191, 193, 194, 195, 196, 197, 199, 200, 202, 203, 204, 205, 207, 208, 209, 211, 213, 217, 218, 219]

    # failed_routes_id = [102, 111, 172]

    failed_routes_id =  [12, 30, 39, 47, 70, 75, 83, 102, 140, 183, 184, 191, 194, 195, 206, 210]

    # %%
    job_queue = []
    for cfg_idx, cfg in enumerate(configs):
        route_path = cfg["route_path"]
        logger.log("======= Routes to be evaluated ========")
        if args.only_test_failed == "True":
            logger.log(f'*** Only eval {len(failed_routes_id)} failed routes: {failed_routes_id} ***')
            fill_zeros = 2
            routes = [f"bench2drive_{str(route_id).zfill(fill_zeros)}.xml" for route_id in failed_routes_id]
        elif args.only_test_failed == "False":
            routes = [x for x in os.listdir(route_path) if x[-4:]==".xml"]
            logger.log(f'*** Eval all {len(routes)} routes ***')
        logger.log("==========================================")
        
        if cfg["benchmark"] == "bench2drive":
            fill_zeros = 3
        else: 
            fill_zeros = 2

        for seed in cfg["seeds"]:
            seed = str(seed)

            base_dir = os.path.join(cfg["out_root"], cfg["agent"], cfg["benchmark"], seed)
            os.makedirs(os.path.join(base_dir, "run"), exist_ok=True)
            os.makedirs(os.path.join(base_dir, "res"), exist_ok=True)
            os.makedirs(os.path.join(base_dir, "out"), exist_ok=True)
            os.makedirs(os.path.join(base_dir, "err"), exist_ok=True)

            for route in routes:
                route_id = route.split("_")[-1][:-4].zfill(fill_zeros)
                route = os.path.join(route_path, route)

                viz_path = os.path.join(base_dir, "viz", route_id)
                os.makedirs(viz_path, exist_ok=True)

                result_file = os.path.join(base_dir, "res", f"{route_id}_res.json")
                # log_file = os.path.join(base_dir, "out", f"{route_id}_out.stdout")
                # err_file = os.path.join(base_dir, "err", f"{route_id}_err.stderr")

                job_file = os.path.join(base_dir, "run", f'eval_{route_id}.bsub')
                
                job = {
                    "cfg": cfg,
                    "route": route,
                    "route_id": route_id,
                    "seed": seed,
                    "viz_path": viz_path,
                    "result_file": result_file,
                    # "log_file": log_file,
                    # "err_file": err_file,
                    "job_file": job_file,
                    "tries": cfg["tries"]
                }

                job_queue.append(job)

    # %%
    carla_world_ports = set(range(10000, 20000, 50))
    carla_streaming_ports = set(range(20000, 30000, 50))
    carla_tm_ports = set(range(30000, 40000, 50))

    # %%
    jobs = len(job_queue)
    progress = tqdm(total = jobs)
    queue_name = "batch_h100"  # TODO: change to your LSF queue name

    while job_queue:
        kill_dead_jobs(job_queue, logger)
        job_queue = filter_completed(job_queue, logger)

        progress.update(jobs - len(job_queue) - progress.n)

        running_jobs = get_running_jobs()
        all_jobs = get_all_jobs()

        used_ports = set()
        for job in job_queue:
            if "job_id" in job and job["job_id"] in all_jobs:
                used_ports.update(job["ports"])

        try:
            with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
                max_num_parallel_jobs = int(f.read())
        except:
            max_num_parallel_jobs = 1

        if len(all_jobs) >= max_num_parallel_jobs:
            # logger.log(f"⏳ Waiting for job slots. Running: {len(running_jobs)}/{max_num_parallel_jobs}")
            print(f"⏳ Waiting for job slots. Running: {len(running_jobs)}/{max_num_parallel_jobs}")
            time.sleep(5)
            continue

        for job in job_queue:
            if job["tries"] <= 0:
                continue

            # Skip if job is already submitted (in any state: RUN, PEND, SUSP, etc.)
            if "job_id" in job and job["job_id"] in all_jobs:
                continue

            # Need to submit this job
            # Make bsub file:
            carla_world_port_start = next(iter(carla_world_ports.difference(used_ports)))
            carla_streaming_port_start = next(iter(carla_streaming_ports.difference(used_ports)))
            carla_tm_port_start = next(iter(carla_tm_ports.difference(used_ports)))

            if job["cfg"]["benchmark"].lower() == "bench2drive":
                generate_bsub_file_bench2drive(job, carla_world_port_start, carla_tm_port_start, queue_name, base_dir, args.compute_node)
                job["ports"] = {carla_world_port_start, carla_tm_port_start}
                used_ports.update(job["ports"])
            else:
                raise NotImplementedError(f"Benchmark {job['cfg']['benchmark']} not implemented.")

            # submit
            # shutil.rmtree(job["viz_path"])
            # time.sleep(60)
            # os.mkdir(job["viz_path"])

            shutil.rmtree(job["viz_path"], ignore_errors=True)
            time.sleep(60)
            os.makedirs(job["viz_path"], exist_ok=True)
            
            # submit job using bsub
            try:
                job_output = subprocess.check_output(f'bsub < {job["job_file"]}', shell=True).decode('utf-8').strip()
                # parse bsub output to get job ID
                # bsub output format is usually: "Job <job_id> is submitted to queue <queue_name>"
                job_id = job_output.split()[1].strip('<>')
            except subprocess.CalledProcessError as e:
                print(f"Failed to submit job: {e}")
                continue
            
            # Update job with actual job_id and corresponding log file paths
            job["job_id"] = job_id
            job["log_file"] = os.path.join(base_dir, "out", f"{job['route_id']}_out.{job_id}.stdout")
            job["err_file"] = os.path.join(base_dir, "err", f"{job['route_id']}_err.{job_id}.stderr")
            job["tries"] -= 1

            # logger.log(f"📝 Updated log files for job {job_id}: {job['log_file']}")

            # Track job submission with logger
            logger.track_route_submit(job["route_id"], job_id, job["tries"], cfg["tries"], job['log_file'])
            
            remaining_route_ids = [int(j["route_id"]) for j in job_queue if j["tries"] > 0] # Get route IDs of remaining jobs in queue
            print(f'Remaining {len(job_queue)} jobs in queue: {remaining_route_ids}')
            break

        time.sleep(20)

    # Generate final summary
    logger.generate_summary()
    print("🎉 All jobs completed! ") 