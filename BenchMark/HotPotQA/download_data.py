from datasets import load_dataset

# 在load_dataset函数中设置cache_dir参数，指定你想要的路径
custom_cache_dir = "./HotPotQA"

ds = load_dataset("hotpotqa/hotpot_qa", "distractor", cache_dir=custom_cache_dir)