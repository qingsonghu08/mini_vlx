## Environment Setup

Install environment from `environment.yml`

## Code Structure Setup

### RNG

- softlink `/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/special/tfx-901/rai-ap/simlingo_data` to `./database`
- softlink `/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/archive/special/tfx-901/models` to `./models`
- softlink `/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/archive/special/tfx-901/models/pretrained` to `./pretrained`
<!-- ln -s /fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/archive/special/tfx-901/models/pretrained ./ -->

## Closed-loop evaluation on Bench2Drive

### RNG

We use `BSUB` to manage evaluation jobs 

1. evaluation for 1 route: `eval_b2d_once.bsub`
2. evaluation for all 220 routes: `auto_eval_simlingo_bsub.sh`
3. get DS and SR: `Bench2Drive/tools/merge_route_json.py`

### H20

We use subprocess to manage evaluation jobs

1. evaluation for all 220 routes: `auto_eval_simlingo_local.sh`


## Train

- `train.bsub`

