# saikouisen_quiz.py - 最高位战规则(SK) 50符以下练习 26/6/22
"""
麻将终局条件计算练习程序

这个程序会自动生成一个随机的麻将终局场景，
并要求你计算在某种情况下的和牌条件。
"""

import random
import json
from cond_lib import *
from rulesets import RULES
import calculation

# 常量定义
QBANK_FILE = 'manual_quiz_archive.json'
SAVE_LIMIT = 100
FU_LIMIT = 50
TEST_INDEX = -1
TYPE_DICT = {}


def _generate_unbounded_geom():
    """生成一个随机整数 k >= 0，其概率与 1/(2^k) 成正比。"""
    k = 0
    # 返回k的概率是(1/2)^(k+1)，与1/(2^k)成正比。
    # 这为每次增量提供了所需的“减半概率”。
    while random.random() < 0.5:
        k += 1
    return k


def _generate_geom_with_max(max_val):
    """
    生成一个在[0, max_val]范围内的随机整数k，其概率与1/(2^k)成正比。
    这是通过对无界生成器进行拒绝抽样来完成的。
    """
    if max_val < 0:
        return 0  # 不应该发生，但作为安全措施
    while True:
        k = _generate_unbounded_geom()
        if k <= max_val:
            return k


def generate_random_scenario():
    """生成一个随机的对局情景和问题"""

    # 1. 选择最高位战规则
    available_rules = {k: v for k, v in RULES.items() if k != "CUS"}
    ruleset_name = "SK"
    rules = available_rules[ruleset_name]

    # 2. 随机生成赛前积分
    # 通过模拟1场比赛来生成更真实的、与规则相关的赛前积分
    start_pts = [0.0] * 4
    hanchan_raw_pts = []
    num_games_to_simulate = 1

    for _ in range(num_games_to_simulate):
        # 为模拟的比赛生成随机的局内点数
        total_points_sim = rules["starting_pts"] * 4
        weights_sim = [random.random() for _ in range(4)]
        total_weight_sim = sum(weights_sim)
        unrounded_pts_sim = [(w / total_weight_sim) * total_points_sim for w in weights_sim]
        simulated_pts_in_hand = [round(p / 100) * 100 for p in unrounded_pts_sim]
        current_sum_sim = sum(simulated_pts_in_hand)
        diff_sim = total_points_sim - current_sum_sim
        simulated_pts_in_hand[random.randint(0, 3)] += diff_sim
        hanchan_raw_pts.append(simulated_pts_in_hand)

        # 使用 game_pts 计算该场模拟比赛的得分
        game_scores = game_pts(
            simulated_pts_in_hand,
            rules["placement_pts"],
            rules["starting_pts"],
            tie_resolution=rules.get("tie_resolution", "split_points"),
            deposit_final_draw_recipient=rules.get("deposit_final_draw_recipient", "first_place")
        )

        # 将原始点数和对应的顺位马打包，然后一起洗牌
        # 这是为了确保剧本被随机分配给四位玩家
        combined = list(zip(hanchan_raw_pts[-1], game_scores))
        random.shuffle(combined)

        # 解包，得到顺序一致但已经被随机分配的点数和分数
        shuffled_pts, shuffled_scores = zip(*combined)

        # 更新 hanchan_raw_pts 为洗牌后的顺序
        hanchan_raw_pts[-1] = list(shuffled_pts)
        game_scores = list(shuffled_scores)

        # 累积得分
        for i in range(4):
            start_pts[i] += game_scores[i]

    # 将最终分数四舍五入到一位小数
    start_pts = [round(p, 1) for p in start_pts]

    # 3. 随机生成本场、场供等参数
    oya = 3
    # 根据概率减半的无上限分布生成本场和场供，并满足 deposit <= honba * 4 的约束

    # 1. 先生成本场数 (honba)
    honba = _generate_unbounded_geom()
    max_deposit = honba * 4

    # 2. 再根据约束生成有效的立直棒数 (deposit)
    deposit = _generate_geom_with_max(max_deposit)
    riichi_status = [0] * 4

    # 4. 根据场供生成局内点数
    # 总点数需要减去场供的点数
    total_points_in_hands = rules["starting_pts"] * 4 - (deposit * 1000)

    # 生成四个随机权重
    weights = [random.random() for _ in range(4)]
    total_weight = sum(weights)

    # 根据权重分配点数
    unrounded_pts = [(w / total_weight) * total_points_in_hands for w in weights]

    # 四舍五入到100的倍数，并处理总和偏差
    pts_in_hand = [round(p / 100) * 100 for p in unrounded_pts]
    current_sum = sum(pts_in_hand)
    diff = total_points_in_hands - current_sum

    # 将偏差加到随机一个选手身上
    pts_in_hand[random.randint(0, 3)] += diff

    # 5. 智能生成问题
    # 预计算当前排名以提出更有意义的问题
    other_players_pts = []
    all_pts = start_pts + other_players_pts

    # 生成 "先行有利" tiebreaker
    sorted_players_for_tiebreaker = sorted(enumerate(all_pts), key=lambda x: (-x[1], x[0]))
    tiebreaker = [0] * len(all_pts)
    for rank, (player_index, _) in enumerate(sorted_players_for_tiebreaker):
        tiebreaker[player_index] = rank

    # 计算当前总分和排名 (模拟当前瞬间流局来评估)
    current_game_pts = game_pts(
        pts_in_hand, rules['placement_pts'], rules['starting_pts'],
        tie_resolution=rules.get("tie_resolution", "split_points"),
        deposit_final_draw_recipient="unclaimed"
    )
    current_total_pts = [round(u + v, 1) for u, v in zip(start_pts, current_game_pts)] + other_players_pts
    current_rank = final_ranking(current_total_pts, tiebreaker)

    # 选择一个非第一、第二名的选手进行提问
    eligible_players = [i for i, rank in enumerate(current_rank) if rank > 2]
    if not eligible_players:  # 如果所有人都是前二，则随机选一个
        eligible_players = list(range(4))
    player_to_ask = random.choice(eligible_players)
    goal_placement = 2

    # 根据第一个半庄的顺位，生成一个选手ID的映射
    player_id_map = list(range(4))
    if num_games_to_simulate > 0:
        first_hanchan_scores = hanchan_raw_pts[0]
        # sorted_indices 将会是 [2, 0, 3, 1] 这样的列表，
        # 代表第一名是原2号，第二名是原0号...
        player_id_map = sorted(range(4), key=lambda i: (-first_hanchan_scores[i], i))

    return {
        "ruleset_name": ruleset_name,
        "rules": rules,
        "start_pts": start_pts,
        "hanchan_raw_pts": hanchan_raw_pts,
        "pts_in_hand": pts_in_hand,
        "oya": oya,
        "honba": honba,
        "deposit": deposit,
        "riichi_status": riichi_status,
        "player_to_ask": player_to_ask,
        "goal_placement": goal_placement,
        "other_players_pts": other_players_pts,
        "tiebreaker": tiebreaker,
        "current_total_pts": current_total_pts,
        "player_id_map": player_id_map
    }


PASSWORD = '11037'
test_flag = False


def assess_quality(scenario, correct_answers):
    """
    评估给定问题的质量。
    - good1: 所有解都在跳满及以内，考察精确计算。
    - good2: 存在两个解的点数差距超过2.1倍，考察策略。
    - good1+2: 同时满足good1和good2。
    - bad1: 所有解都是最低的1番牌，过于简单。
    - bad2: 所有解都在倍满及以上，过于极端。
    - normal: 其他情况。
    """
    player_to_ask = scenario['player_to_ask']
    is_oya = player_to_ask == scenario['oya']

    # --- 1. 数据准备 ---
    # 评估时，将无解 "✕" 视为 999999
    all_answers = correct_answers[1:]

    # a. 用于倍数比较的数值列表，"✕"按999999分计算
    all_scores = []
    # 遍历所有答案，i=3代表自摸解
    for i, ans in enumerate(all_answers):
        if ans == "✕":
            all_scores.append(999999)
            continue

        # 索引i=3是自摸解
        if i == 3:
            base_x, base_y = 0, 0
            if isinstance(ans, tuple):
                base_x, base_y = ans
            elif isinstance(ans, int):
                base_x, base_y = ans, ans  # 兼容上游返回整数的情况

            if is_oya:
                # 亲家自摸 "X all"，总点数为 3X
                all_scores.append(base_x * 3)
            else:
                # 子家自摸 (X, Y)，总点数为 2X + Y
                all_scores.append(base_x * 2 + base_y)
        # 索引0,1,2是荣和解
        else:
            if isinstance(ans, int):
                all_scores.append(ans)

    # b. 用于bad1判断的有效和牌解列表 (不含"✕")
    valid_answers = [ans for ans in all_answers if ans != "✕"]

    if not all_scores:
        return "normal"

    # --- 2. 按优先级评级 ---

    # bad2 (最高优先级): 所有解都在倍满及以上
    bad2_threshold = 24000 if is_oya else 16000
    if all(score >= bad2_threshold for score in all_scores):
        return "bad2"

    # bad1: 所有解都是最低的1番牌
    def is_1fan(ans):
        if isinstance(ans, tuple):  # 自摸
            return (ans[0] == 500 and ans[1] == 500) if is_oya else (ans[0] == 300 and ans[1] == 500)
        else:  # 荣和
            return ans <= 1500 if is_oya else ans <= 1000

    if valid_answers and all(is_1fan(ans) for ans in valid_answers):
        return "bad1"

    # good1: 所有解都在跳满及以内
    good1_threshold = 18000 if is_oya else 12000
    good1_flag = all(score <= good1_threshold for score in all_scores)

    # good2: 存在解的差距 > 2.5倍
    all_scores.sort()
    for i in range(len(all_scores)):
        for j in range(i + 1, len(all_scores)):
            if all_scores[j] > all_scores[i] * 2.5:
                return "good1+2" if good1_flag else "good2"

    if good1_flag: return "good1"

    # normal (最低优先级)
    return "normal"


def assess_difficulty(scenario, correct_answers):
    """
    评估给定问题的难度。
    - easy: 3种荣和解完全相同。
    - normal: 2 种不同的荣和解。
    - hard1: 3 种不同的荣和解，
    - hard2: normal/easy 难度下的自摸炸庄。
    - hard1+2: hard1 难度下的自摸炸庄。
    """
    # 1. 基础难度 (基于荣和解)
    ron_answers = {str(ans) for ans in correct_answers[1:4]}
    num_unique_ron = len(ron_answers)
    if num_unique_ron == 1:
        difficulty = "easy"
    elif num_unique_ron == 2:
        difficulty = "normal"
    else:  # num_unique_ron == 3
        difficulty = "hard1"

    # 2. 检查是否发生 "自摸炸庄" 导致难度升级
    tsumo_bomb_possible = False
    player_to_ask = scenario['player_to_ask']
    oya = scenario['oya']

    # 仅当主角是子家且自摸有解时，才进行炸庄难度判断
    if player_to_ask != oya and isinstance(correct_answers[4], tuple):
        tsumo_solution = correct_answers[4]
        # Y-X: 亲家支付 - 子家支付。将其转换为积分差再比较。
        transfer_diff_score = tsumo_solution[1] - tsumo_solution[0]

        current_pts = scenario["pts_in_hand"]
        oya_score = current_pts[oya]

        # 找出最接近亲家的追赶者分数
        other_scores = [
            score for i, score in enumerate(current_pts)
            if i != player_to_ask and score < oya_score
        ]

        if other_scores:
            # 找出最接近亲家的追赶者分数
            closest_score = max(other_scores)

            # 亲家的安全垫（积分）
            oya_safety_cushion = oya_score - closest_score

            # 如果自摸的点数转移效果（已转换为积分）足以抹平亲家的安全垫，则视为炸庄
            if transfer_diff_score >= oya_safety_cushion:
                tsumo_bomb_possible = True

    if tsumo_bomb_possible:
        if difficulty == "easy":
            difficulty = "hard2"
        if difficulty == "normal":
            difficulty = "hard2"
        if difficulty == "hard1":
            difficulty = "hard1+2"

    return difficulty


def get_non_empty_input(prompt):
    """循环提示直到用户输入非空内容"""
    while True:
        user_input = input(prompt)
        if user_input.strip():
            return user_input
        else:
            print("输入不能为空，请重新输入。", flush=True)


def start_quiz(use_archive=False):
    """开始一个练习会话"""

    while True:
        if use_archive:
            # --- 1. 从题库加载题目, 随机抽题并展示 ---
            try:
                with open(QBANK_FILE, 'r', encoding='utf-8') as f:
                    archive = json.load(f)
                if not archive:
                    print(f"\n题库 '{QBANK_FILE}' 为空，无法开始考试。", flush=True)
                    print("请先运行 saikouisen_quiz.py 生成题库。", flush=True)
                    return
            except (FileNotFoundError, json.JSONDecodeError):
                print(f"\n未找到或无法解析题库文件 '{QBANK_FILE}'。", flush=True)
                print("请先运行 saikouisen_quiz.py 生成题库。", flush=True)
                return

            quiz_data = random.choice(archive)
            scenario = quiz_data["scenario"]

            # 用于测试
            # while True:
            #     quiz_data = random.choice(archive)
            #     scenario = quiz_data["scenario"]
            #     if quiz_data["quality"].startswith("good1") and quiz_data["difficulty"] == "hard1+2":
            #         break

            # # 用于测试
            # global TEST_INDEX, FU_LIMIT
            # if FU_LIMIT == 50:
            #     FU_LIMIT = 150
            #     TEST_INDEX += 1
            # else:
            #     FU_LIMIT = 50
            # quiz_data = list(archive)[TEST_INDEX]
            # print(f"INDEX={TEST_INDEX}, FU={FU_LIMIT}")
            # scenario = quiz_data["scenario"]

            # 自动补充 'rules' 对象
            if "rules" not in scenario and "ruleset_name" in scenario:
                ruleset_name = scenario["ruleset_name"]
                if ruleset_name in RULES:
                    scenario["rules"] = RULES[ruleset_name]
                else:
                    print(f"\n[警告] 在规则集 '{ruleset_name}' 中未找到，将使用默认规则。", flush=True)
                    # 可以选择一个默认规则，例如 "SK"
                    scenario["rules"] = RULES["SK"]


        else:
            # --- 1. 场景生成 ---
            scenario = generate_random_scenario()

            if scenario is None:
                print("无法生成或获取场景，练习中止。", flush=True)
                return

        rules = scenario["rules"]
        all_pts = scenario["start_pts"] + scenario["other_players_pts"]
        tiebreaker = scenario["tiebreaker"]

        player_names = ['A', 'B', 'C', 'D']
        player_id_map = scenario.get("player_id_map", list(range(4)))
        inverse_map = [0] * 4
        for new_idx, old_idx in enumerate(player_id_map):
            inverse_map[old_idx] = new_idx

        player = scenario["player_to_ask"]
        player_name = player_names[inverse_map[player]]
        other_player_names = sorted([name for name in player_names if name != player_name])

        # --- 2. 计算所有正确答案 ---
        correct_answers = []

        # 答案①
        pts_copy_draw = scenario['pts_in_hand'].copy()
        game_pts_draw = game_pts(pts_copy_draw, rules["placement_pts"], rules["starting_pts"],
                                 tie_resolution=rules.get("tie_resolution", "split_points"),
                                 deposit_final_draw_recipient="unclaimed")
        total_pts_draw = [round(u + v, 1) for u, v in zip(all_pts, game_pts_draw)]
        final_rank_draw = final_ranking(total_pts_draw, tiebreaker)
        correct_answers.append(
            sorted([player_names[inverse_map[i]] for i, rank in enumerate(final_rank_draw) if rank <= 2]))

        # 答案②, ③, ④
        goal = scenario["goal_placement"]
        oya_tsumo, ko_tsumo, oya_ron, ko_ron = generate_all_possible_points(
            kiriage_mangan=rules.get("kiriage_mangan", True),
            allow_double_yakuman=rules.get("allow_double_yakuman", True),
            allow_composite_yakuman=rules.get("allow_composite_yakuman", True), fu_limit=FU_LIMIT)
        other_player_named_map = {player_names[inverse_map[i]]: i for i in range(4) if i != player}
        for target_name in other_player_names:
            target_player_index = other_player_named_map[target_name]
            pts_list = oya_ron if player == scenario["oya"] else ko_ron
            result = calculation.calculate_ron_conditions(player, target_player_index, scenario["oya"],
                                                          scenario["pts_in_hand"], scenario["honba"],
                                                          scenario["deposit"],
                                                          scenario["riichi_status"], all_pts, goal, tiebreaker, rules,
                                                          pts_list, halt=True)
            correct_answers.append(result)

        # 答案⑤
        pts_list_tsumo = oya_tsumo if player == scenario["oya"] else ko_tsumo
        result_tsumo = calculation.calculate_tsumo_conditions(player, scenario["oya"], scenario["pts_in_hand"],
                                                              scenario["honba"], scenario["deposit"],
                                                              scenario["riichi_status"], all_pts, goal, tiebreaker,
                                                              rules,
                                                              pts_list_tsumo, halt=True)
        correct_answers.append(result_tsumo)

        difficulty = assess_difficulty(scenario, correct_answers)
        quality = assess_quality(scenario, correct_answers)
        if test_flag:
            if difficulty.startswith("hard") and quality.startswith("good"):
                # 均衡出题
                if (difficulty, quality) not in TYPE_DICT:
                    TYPE_DICT[(difficulty, quality)] = 1
                    break
                if TYPE_DICT[(difficulty, quality)] < SAVE_LIMIT:
                    TYPE_DICT[(difficulty, quality)] += 1
                    break
        else:
            if not quality[:3].startswith("bad"):
                break

    # --- 保存到JSON文件 ---
    # 创建 scenario 的副本
    if test_flag:
        scenario_to_save = scenario.copy()
        # 从副本中移除 'rules' 对象，因为它可以在加载时根据 'ruleset_name' 重新生成
        scenario_to_save.pop('rules', None)

        quiz_data_to_save = {
            "scenario": scenario_to_save,
            "quality": quality,
            "difficulty": difficulty
        }

        # 读取、追加并写回JSON文件
        try:
            try:
                with open('saikouisen_quiz_archive.json', 'r', encoding='utf-8') as f:
                    archive = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                archive = []

            archive.append(quiz_data_to_save)

            with open('saikouisen_quiz_archive.json', 'w', encoding='utf-8') as f:
                json.dump(archive, f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"\n[系统提示] 保存题目到 'saikouisen_quiz_archive.json' 时出错: {e}", flush=True)

        return

    # --- 3. 打印场景和所有问题 ---

    WIND_MAP = {0: "东", 1: "南", 2: "西", 3: "北"}

    hanchan_raw_pts = scenario.get("hanchan_raw_pts", [])
    num_hanchan_done = len(hanchan_raw_pts)
    num_total_hanchan = num_hanchan_done + 1
    current_hanchan_num = num_hanchan_done + 1

    tiebreaker_rule_detail = f"前 {num_hanchan_done} 半庄顺位在先者优先晋级" if num_hanchan_done > 0 else "座次靠前者优先晋级"

    print(f"\n在发王战的 {num_total_hanchan} 半庄淘汰赛 (同组 {num_total_hanchan} 半庄累计积分前两名晋级。"
          f"积分相同时{tiebreaker_rule_detail}) 中, ", flush=True)

    if num_hanchan_done > 0:
        print(f"第 {num_hanchan_done} 半庄结束时的持点如下。", flush=True)
        for i, h_pts in enumerate(hanchan_raw_pts):
            pts_list = [f"{player_names[j]}：{h_pts[player_id_map[j]]}" for j in range(4)]
            pts_str = "　".join(pts_list)
            print(f"    {pts_str}", flush=True)

    honba = scenario['honba']
    riichi_sticks = scenario['deposit']
    honba_str = f"**{honba} 本场**" if honba > 0 else f"{honba} 本场"
    deposit_str = f"**({riichi_sticks * 1000} 点供托)**" if riichi_sticks > 0 else "(无供托)"
    print(f"现在是第 {current_hanchan_num} 半庄的南 4 局 {honba_str} {deposit_str}:", flush=True)

    pts_in_hand = scenario['pts_in_hand']
    seating = {}
    for i in range(4):
        seat_wind_index = (i - scenario['oya'] + 4) % 4
        seat_wind = WIND_MAP[seat_wind_index]
        seating[i] = seat_wind

    ordered_player_indices = sorted(range(4), key=lambda i: (i - scenario['oya'] + 4) % 4)
    pts_in_hand_detailed_list = [f"{seating[j]}家 ({player_names[inverse_map[j]]}) {pts_in_hand[j]}" for j in
                                 ordered_player_indices]
    pts_in_hand_detailed_str = "    " + "　".join(pts_in_hand_detailed_list)
    print(pts_in_hand_detailed_str, flush=True)

    print("根据以上情况回答下列问题。回答和牌点数时请以 **50 符以下的点数** 作答。", flush=True)
    print("-" * 30, flush=True)

    # 如果主角是亲家，为荣和问题添加提示
    is_oya = (player == scenario['oya'])
    oya_warning = f" ({player_name} 是**亲家**)" if is_oya else ""

    questions = [
        "① 假设南 4 局流局且全员不听，晋级的 2 人是谁",
        f"② {player_name} 荣和 {other_player_names[0]} 晋级所需的最低点数{oya_warning}",
        f"③ {player_name} 荣和 {other_player_names[1]} 晋级所需的最低点数",
        f"④ {player_name} 荣和 {other_player_names[2]} 晋级所需的最低点数",
        f"⑤ {player_name} 自摸和牌晋级所需的最低点数"
    ]
    for q in questions:
        print(q, flush=True)
    print("-" * 30, flush=True)

    # --- 4. 收集所有用户答案 ---
    # 根据玩家是否为庄家，动态生成问题5的示例和荣和问题的警告
    is_oya = (player == scenario['oya'])
    q5_example = "例如: 2000 all" if is_oya else "例如: 1000, 2000"

    student_answers_raw = []

    if test_flag:
        print("已进入测试模式，将直接显示答案。", flush=True)
        # 填充虚拟答案以运行批改逻辑
        student_answers_raw = [''] * 5
    else:
        student_answers_raw.append(get_non_empty_input("答案① (例如: A, B): "))
        student_answers_raw.append(get_non_empty_input(f"答案② ({player_name} 荣和 {other_player_names[0]}): "))
        student_answers_raw.append(get_non_empty_input(f"答案③ ({player_name} 荣和 {other_player_names[1]}): "))
        student_answers_raw.append(get_non_empty_input(f"答案④ ({player_name} 荣和 {other_player_names[2]}): "))
        student_answers_raw.append(get_non_empty_input(f"答案⑤ ({player_name} 自摸, {q5_example}): "))

    # --- 5. 批改并展示结果 ---
    print("\n" + "=" * 30, flush=True)
    print(" " * 10 + "批改结果", flush=True)
    print("=" * 30, flush=True)

    correct_answers_count = 0
    results = []

    # 批改 Q1
    try:
        # 修正后的答案解析：
        # 直接遍历字符串，只提取有效的玩家代号字符 (A, B, C, D)
        # 这种方法能兼容 "ab", "a,b", "a和b" 等多种格式，但无法处理 "a and b"
        student_ans_1_upper = student_answers_raw[0].upper()
        ans1_parsed = sorted([char for char in student_ans_1_upper if char in "ABCD"])

        is_correct = (ans1_parsed == correct_answers[0])
        # 为了显示，将被解析的答案格式化。如果解析后为空，则显示原始输入。
        student_display_ans = ", ".join(ans1_parsed) if ans1_parsed else student_answers_raw[0]

        results.append(
            {"student": student_display_ans, "correct": ", ".join(correct_answers[0]), "is_correct": is_correct})
        if is_correct: correct_answers_count += 1
    except:
        results.append(
            {"student": student_answers_raw[0], "correct": ", ".join(correct_answers[0]), "is_correct": False})

    # 批改 Q2, Q3, Q4
    for i in range(1, 4):
        student_ans = student_answers_raw[i].strip()
        correct_ans = correct_answers[i]
        is_correct = False
        try:
            # 尝试将双方都转为整数比较
            is_correct = (int(student_ans) == correct_ans)
        except (ValueError, TypeError):
            # 如果转换失败，检查是否为 "无法晋级" 的情况
            is_correct = (student_ans.lower() == 'x' and correct_ans == "✕")

        results.append({"student": student_ans, "correct": str(correct_ans), "is_correct": is_correct})
        if is_correct: correct_answers_count += 1

    # 批改 Q5
    student_ans_5 = student_answers_raw[4].strip()
    correct_ans_5 = correct_answers[4]
    is_correct = False

    is_oya = player == scenario['oya']
    correct_str_5 = str(correct_ans_5)
    if isinstance(correct_ans_5, tuple):
        correct_str_5 = str(tuple(sorted(correct_ans_5)))
    if is_oya and correct_ans_5 != "✕":
        correct_str_5 += " all"

    try:
        if correct_ans_5 == "✕":
            if student_ans_5.lower() == 'x':
                is_correct = True
        else:
            ans5_raw = (student_ans_5.lower().replace("-", ",").replace("/", ",").replace("all", "").replace("∀", "").
                        replace("每人", "").replace(" ", "").replace("(", "").replace(")", ""))
            parts = [int(p) for p in ans5_raw.split(',')]
            ans5_parsed = None

            if is_oya:
                if len(parts) == 1: ans5_parsed = parts[0]
            else:
                if len(parts) == 2: ans5_parsed = tuple(sorted(parts))

            correct_ans_5_sorted = tuple(sorted(correct_ans_5)) if isinstance(correct_ans_5, tuple) else correct_ans_5
            is_correct = (ans5_parsed == correct_ans_5_sorted)

    except (ValueError, TypeError):
        # 如果学生输入无法解析为数字/元组，但正确答案是✕，则不应判对
        # 除非学生输入了'x'，这在try块的第一部分已经处理
        pass

    results.append({"student": student_ans_5, "correct": correct_str_5, "is_correct": is_correct})
    if is_correct: correct_answers_count += 1

    # 打印结果
    for i, res in enumerate(results):
        status = "✓ 正确" if res["is_correct"] else "✗ 错误"
        print(f"\n问题 {i + 1}: [{status}]", flush=True)
        print(f"  - 你的答案: {res['student']}", flush=True)
        if not res['is_correct']:
            print(f"  - 正确答案: {res['correct']}", flush=True)

    # --- 6. 总结 ---
    print("\n" + "=" * 30, flush=True)
    print(f"答题结束！您答对了 {correct_answers_count} / {len(questions)} 题。", flush=True)

    # --- 7. 评估并展示难度与质量 ---
    print("-" * 30, flush=True)
    print(f"本题难度评估: {difficulty.upper()}", flush=True)
    print(f"本题质量评估: {quality.upper()}", flush=True)
    print("=" * 30, flush=True)


if __name__ == "__main__":
    while True:
        print("\n请选择练习模式:", flush=True)
        print("1. 练习", flush=True)
        print("2. 考试", flush=True)
        print("0. 退出", flush=True)
        choice = get_non_empty_input("你的选择: ")

        if choice == '0':
            break
        elif choice == '1':
            start_quiz()
        elif choice == '2':
            start_quiz(use_archive=True)
        elif choice == PASSWORD:
            test_flag = True
            for i in range(SAVE_LIMIT * 9):
                start_quiz()
                print(f"SAVE {i + 1}/{SAVE_LIMIT * 9}")
            break
        else:
            print("无效输入，请重新选择。", flush=True)
