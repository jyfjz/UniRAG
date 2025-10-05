import json


def calculate_scores(file_path):
    xiao_ha_score = 0
    light_score = 0

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            res_list = data.get('res', [])

            for res_group in res_list:
                # 处理第一名
                first_place = res_group.get('第一名', {})
                if '回答者' in first_place:
                    if first_place['回答者'] == '小哈':
                        xiao_ha_score += 2
                    elif first_place['回答者'] == '莱特':
                        light_score += 2

                # 处理第二名
                second_place = res_group.get('第二名', {})
                if '回答者' in second_place:
                    if second_place['回答者'] == '小哈':
                        xiao_ha_score += 1
                    elif second_place['回答者'] == '莱特':
                        light_score += 1

    return xiao_ha_score, light_score


if __name__ == "__main__":
    file_path = 'Evaliterature_2.jsonl'  # 替换为你的JSONL文件路径
    xh, lt = calculate_scores(file_path)
    print(f"小哈的总分：{xh}")
    print(f"莱特的总分：{lt}")