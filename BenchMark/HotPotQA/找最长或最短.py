from tools import read_jsonl_to_list




# 找最长
def find_max_len(filename):
    data_list = read_jsonl_to_list(filename)
    max_len = 0
    id = ""

    for each in data_list:
        if each["length"] > max_len:
            max_len = each["length"]
            id = each["_id"]

    print(id)
    print(max_len)


# 找最短
def find_min_len(filename):
    data_list = read_jsonl_to_list(filename)
    min_len = 100000000
    id = ""
    for each in data_list:
        if each["length"] < min_len:
            min_len = each["length"]
            id = each["_id"]
    print(id)
    print(min_len)


if __name__ == '__main__':
    filename = "hotpotqa_lite.jsonl"
    find_max_len(filename)
    find_min_len(filename)