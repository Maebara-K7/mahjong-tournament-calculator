# rulesets.py
# 这个文件用于存储各种预设的麻将规则集

RULES = {
    "ML": {
        "name": "M-League 规则",
        "placement_pts": [45, 5, -15, -35],
        "starting_pts": 25000,
        "kiriage_mangan": True,
        "allow_double_yakuman": False,
        "allow_composite_yakuman": True,
        "tie_resolution": "split_points",
        "has_west_round": False,
        "continue_on_negative_score": True,
        "dealer_continuation_in_1st": True,
        "deposit_final_draw_recipient": "first_place"
    },

    "TH": {
        "name": "天凤比赛场 规则",
        "placement_pts": [50, 20, 0, -70],
        "starting_pts": 25000,
        "kiriage_mangan": False,
        "allow_double_yakuman": False,
        "allow_composite_yakuman": True,
        "tie_resolution": "seating",
        "has_west_round": True,
        "west_round_entry_threshold": 30000,
        "continue_on_negative_score": False,
        "dealer_continuation_in_1st": False,
        "deposit_final_draw_recipient": "first_place"
    },

    "JT": {
        "name": "雀魂比赛场 规则",
        "placement_pts": [15, 5, -5, -15],
        "starting_pts": 25000,
        "kiriage_mangan": False,
        "allow_double_yakuman": True,
        "allow_composite_yakuman": True,
        "tie_resolution": "seating",
        "has_west_round": True,
        "west_round_entry_threshold": 30000,
        "continue_on_negative_score": False,
        "dealer_continuation_in_1st": False,
        "deposit_final_draw_recipient": "first_place"
    },

    "SK": {
        "name": "最高位战 规则",
        "placement_pts": [30, 10, -10, -30],
        "starting_pts": 30000,
        "kiriage_mangan": True,
        "allow_double_yakuman": False,
        "allow_composite_yakuman": True,
        "tie_resolution": "split_points",
        "has_west_round": False,
        "continue_on_negative_score": True,
        "dealer_continuation_in_1st": True,
        "deposit_final_draw_recipient": "unclaimed"
    },

    "CUS": {
        "name": "雀魂比赛场 规则",
        "placement_pts": [30, 10, -10, -30],
        "starting_pts": 25000,
        "kiriage_mangan": False,
        "allow_double_yakuman": False,
        "allow_composite_yakuman": True,
        "tie_resolution": "seating",
        "has_west_round": True,
        "west_round_entry_threshold": 30000,
        "continue_on_negative_score": False,
        "dealer_continuation_in_1st": False,
        "deposit_final_draw_recipient": "first_place"
    },

    "CUS2": {
        "name": "雀魂比赛场 规则",
        "placement_pts": [30, 10, -10, -30],
        "starting_pts": 25000,
        "kiriage_mangan": False,
        "allow_double_yakuman": True,
        "allow_composite_yakuman": True,
        "tie_resolution": "seating",
        "has_west_round": True,
        "west_round_entry_threshold": 30000,
        "continue_on_negative_score": False,
        "dealer_continuation_in_1st": False,
        "deposit_final_draw_recipient": "first_place"
    },

    "JPML": {
        "name": "日本职业麻将联盟 (连盟) 规则",
        # 连盟：顺位马随「水上人数」(终局点数 >= 30000 的人数) 变化
        "placement_pts": {
            "threshold": 30000,
            "by_floaters": {
                0: [0, 0, 0, 0],
                1: [12, -1, -3, -8],
                2: [8, 4, -4, -8],
                3: [8, 3, 1, -12],
                4: [0, 0, 0, 0]
            }
        },
        "starting_pts": 30000,
        "kiriage_mangan": False,
        "allow_double_yakuman": False,
        "allow_composite_yakuman": True,
        "tie_resolution": "split_points",
        "has_west_round": False,
        "continue_on_negative_score": True,
        "dealer_continuation_in_1st": True,
        "deposit_final_draw_recipient": "unclaimed"
    },

    "WRC": {
        "name": "WRC 世界立直麻将锦标赛 规则",
        "placement_pts": [15, 5, -5, -15],
        "starting_pts": 30000,
        "kiriage_mangan": True,
        "allow_double_yakuman": False,
        "allow_composite_yakuman": True,
        "tie_resolution": "split_points",
        "has_west_round": False,
        "continue_on_negative_score": True,
        "dealer_continuation_in_1st": True,
        "deposit_final_draw_recipient": "unclaimed"
    },

    "WRCR": {
        "name": "WRC-R 规则 (马点 30-10)",
        "placement_pts": [30, 10, -10, -30],
        "starting_pts": 30000,
        "kiriage_mangan": True,
        "allow_double_yakuman": False,
        "allow_composite_yakuman": True,
        "tie_resolution": "split_points",
        "has_west_round": False,
        "continue_on_negative_score": True,
        "dealer_continuation_in_1st": True,
        "deposit_final_draw_recipient": "unclaimed"
    },

    "GSZ": {
        "name": "国内公式战 规则 (15-5 切上)",
        "placement_pts": [15, 5, -5, -15],
        "starting_pts": 25000,
        "kiriage_mangan": True,
        "allow_double_yakuman": True,
        "allow_composite_yakuman": True,
        "tie_resolution": "seating",
        "has_west_round": True,
        "west_round_entry_threshold": 30000,
        "continue_on_negative_score": False,
        "dealer_continuation_in_1st": False,
        "deposit_final_draw_recipient": "first_place"
    }
}