from tools import read_jsonl_to_list



filename = "gmzz_1"
analysis = read_jsonl_to_list(f"{filename}/{filename}_text_analysis.jsonl")
for each in analysis:
    print(f"index:{each['index']}")
    print("SeedTag-General:")
    for e in each["result"]["SeedTags-General"]:
        print(e["TypeName"])

    print("SeedTag-Core:")
    for e in each["result"]["SeedTags-Core"]:
        print(e["TypeName"])

    if "EvolutionNotes" in each["result"]:
        print("EvolutionNotes:")
        print(each["result"]["EvolutionNotes"])
print(analysis)