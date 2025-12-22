# prompt_example = "Below is an example of the exact format for analysis. Copy its style and wording exactly.\n\nRisk analysis:\n{collision risk: False,\n speed risk: True,\n direction risk: True,\n pedestrian risk: False,\n stop sign risk: False,\n traffic light risk: False}\n\nAction:\nspeed: reduce speed from 7.4 m/s to 3.5 m/s\ndirection: adjust direction to the left\n"
prompt_example = "Example: \n\nRisk analysis:\n{collision risk: False,\n speed risk: True,\n direction risk: True,\n pedestrian risk: False,\n stop sign risk: False,\n traffic light risk: False}\n\nAction:\nspeed: reduce speed from 7.4 m/s to 3.5 m/s\ndirection: adjust direction to the left\n"
perfect_answer = "Risk analysis:\n{collision risk: False,\n speed risk: False,\n direction risk: False,\n pedestrian risk: False,\n stop sign risk: False,\n traffic light risk: False}\n\nAction:\nspeed: maintain speed at <SPEED> m/s\ndirection: maintain direction\n"

def extract_simple_json_answer(generated_data, keep_one_digit=True):
    rough_waypoints = generated_data['pred_speed_wps']
    rough_route = generated_data['pred_route']
    simple_json = generated_data['simple_json']
    # risk = simple_json['Risk Analysis']
    # action = simple_json['Action Suggestion']
    old_speed = generated_data['detail']['check_speed']['pred_three_speed']
    new_speed = generated_data['detail']['check_speed']['gt_three_speed']

    if keep_one_digit:
        old_speed_1 = round(old_speed, 1)
        new_speed_1 = round(new_speed, 1)

        if not simple_json['Action Suggestion']['speed']:
            simple_json['Action Suggestion']['speed'] = f'maintain speed at {old_speed_1} m/s'
        else:
            simple_json['Action Suggestion']['speed'] = simple_json['Action Suggestion']['speed'].replace(str(old_speed), str(old_speed_1))
            if str(new_speed) in simple_json['Action Suggestion']['speed']:
                simple_json['Action Suggestion']['speed'] = simple_json['Action Suggestion']['speed'].replace(str(new_speed), str(new_speed_1))
        
    answer = dict_to_answer(simple_json)
    return answer, rough_waypoints, rough_route, prompt_example


def dict_to_answer(data: dict) -> str:
    """    
    Risk analysis:
    {collision risk: False,
     speed risk: True,
     ...}
    
    Action:
    speed: reduce speed from ...
    direction: adjust direction to ...
    """

    risk_items = [
        f"{k}: {v}"          # v 已经是 Python bool，str(v) 会得到首字母大写
        for k, v in data["Risk Analysis"].items()
    ]
    risk_block = "Risk analysis:\n{" + ",\n ".join(risk_items) + "}"

    action_items = [
        f"{k}: {v}"
        for k, v in data["Action Suggestion"].items()
    ]
    action_block = "Action:\n" + "\n".join(action_items)

    return f"{risk_block}\n\n{action_block}\n"


