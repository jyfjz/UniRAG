import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_core import call_LLM

QUERY = '''How does the protagonist feel about their father's role as a minister?
'''

STANDARD_ANSWER = '''The protagonist admires their father's role as a minister, seeing him as a good preacher who is well-liked in the rural churches. They appreciate his calm exhortation of God's grace and his ability to inspire church committees.'''

UNIRAG_ANSWER = '''Frank, the protagonist, has a complex and multifaceted relationship with his father, Nathan Drum, and his role as a Methodist minister. This relationship is shaped by familial dynamics, internal struggles, and the broader context of loss and trauma they face as a family.\n\n### **Frank’s Perception of His Father’s Role**\n\nNathan is portrayed as a deeply compassionate and dedicated minister, balancing his pastoral duties with his role as a father. Frank admires his father’s commitment to faith and community, particularly in moments of crisis, such as when Nathan uses his war experiences to help Frank and Jake navigate their emotions about death. This respect is further bolstered by Nathan’s calm demeanor and thoughtful guidance, especially in difficult situations, like mediating conflicts within the community, such as with Travis Klement.\n\nHowever, Frank also feels the weight of his father’s expectations and the public scrutiny that comes with being a minister’s son. The role places significant pressure on the family, leading to tensions, particularly with Frank’s mother, Ruth, who struggles with her life as a minister’s wife. Ruth’s dissatisfaction and her coping mechanisms, such as turning to alcohol, highlight the personal sacrifices Nathan’s role demands, which Frank witnesses and internalizes. This creates a sense of responsibility in Frank, but also a feeling of inadequacy, as he struggles to live up to the moral and spiritual example set by his father.\n\n### **Family Tensions and Emotional Struggles**\n\nNathan’s role as a minister intersects with family tensions, especially in the aftermath of Ariel’s death. Frank observes his father’s emotional turmoil and grapples with his own feelings of helplessness. While Nathan seeks solace in his faith, Frank questions God and the fairness of their suffering. This divergence in coping mechanisms creates a subtle rift between them, with Frank’s internal conflict further complicated by his awareness of Nathan’s war trauma. These moments of vulnerability humanize Nathan for Frank, revealing the personal burden of his father’s responsibilities.\n\n### **Conclusion**\n\nOverall, Frank’s feelings about his father’s role as a minister are layered and conflicting. He respects Nathan’s dedication and compassion but is also acutely aware of the challenges and sacrifices that come with it. The interplay between Nathan’s pastoral duties, his wartime trauma, and his role as a father creates a complex dynamic that shapes Frank’s emotional journey. Frank’s struggle to reconcile his own guilt and grief with his father’s faith and resilience underscores the tension between admiration and personal conflict in their relationship.
'''

LIGHTRAG_ANSWER = '''The protagonist, Frank, has a complex relationship with his father, who is a Methodist minister. Frank respects his father deeply and is influenced by his teachings and sense of duty, but he also struggles with the weight of his father's role, especially in the context of the family's personal tragedies.

Throughout the narrative, Frank observes his father’s unwavering commitment to his congregation and his calm, thoughtful preaching style. This dedication earns his father a respected place in the community, as seen in his involvement in pastoral duties like conducting funerals and offering marital counseling. However, Frank is also aware of the emotional toll this role takes on his father, particularly after the death of his sister, Ariel. His father’s stoic exterior and internal strength in the face of grief are both admirable and burdensome for Frank.

Frank’s feelings are further complicated by moments of tension and misunderstanding. For instance, Frank becomes angry with his father for withholding information about Ariel’s death, which creates a rift between them. Yet, Frank also seeks his father’s guidance and support during difficult times, indicating a deep, though sometimes strained, bond. The father’s sermons often focus on trusting God, a theme Frank grapples with as he navigates his own feelings of guilt and grief.

Overall, Frank’s relationship with his father is characterized by a mix of admiration, frustration, and a desire for connection. He sees his father as a figure of authority and moral guidance but also as a man burdened by his responsibilities and personal losses.

'''

GRAPHRAG_ANSWER = '''The burial of the dead man, likely referring to Bobby Cole, holds profound significance in the narrative, serving as a pivotal event that shapes the emotional and social dynamics of the New Bremen community. This event brings together key figures such as Gus, Mr. van der Waal, and The Captain, highlighting their roles and the community's collective response to death and mourning [Data: Reports (20, 41, 74)].

### Community Gathering and Shared Grief  
The burial acts as a focal point for the community, emphasizing the importance of rituals in their social fabric. It is attended by prominent individuals like Gus, who plays an active role in the funeral by digging the grave and delivering an emotional speech, underscoring the event's impact on him and the community. Mr. van der Waal, a respected coroner and mortician, also plays a crucial role by handling the coffin and driving the hearse, reflecting the practical and social importance of funeral arrangements [Data: Reports (20, 41, 74)]. The event is further marked by Mother's offer to sing, showcasing the community's collective effort to honor the deceased and their close-knit nature [Data: Reports (41)].

### Emotional and Spiritual Impact  
The burial deeply affects key figures, particularly The Captain, who experiences a crisis of faith during the burial of Ariel. This event challenges his role as a religious leader and underscores the community's reliance on him for spiritual guidance. Gus provides emotional support to The Captain, highlighting the mutual respect and collaboration among community members during times of grief [Data: Reports (20)]. The emotional weight of the burial is further emphasized by the community's grief and reflection, which bring together figures like Gus and Doyle, who are deeply affected by the event [Data: Reports (74)].

### Broader Context of Mortality  
The burial is part of a broader pattern of mortality in the region, referred to as the 'Deaths of the Summer.' This recurring issue of deaths may have significant emotional and social implications for the community, affecting their well-being and stability. The cemetery, where the burial takes place, holds both emotional and practical significance, serving as a key location that connects the community to its past and ongoing struggles [Data: Reports (41, 74)].

In summary, the dead man's burial is a significant event that not only brings the community together but also highlights the emotional, spiritual, and social challenges they face. It underscores the roles of key figures and the community's collective response to death, making it a central moment in the narrative 
'''

COMPARE_PROMPT = '''你是一个阅读理解问题回答的评阅人，你现在需要分出一个问题的多个回答的好坏情况，
阅读的部分省略了，你只需要对照标准答案对回答质量进行排序。
问题如下：
{query}
标准答案如下：
{standard}
几个不容的回答如下：
{answers}

你的回答格式为JSON，举例如下：
{{
    "第一名":{{"回答者":<你认为的第一名的回答者名称>,"理由":<你的理由>}},
    "第二名":{{"回答者":<你认为的第二名的回答者名称>,"理由":<你的理由>}},
    "第三名":{{"回答者":<你认为的第三名的回答者名称>,"理由":<你的理由>}},
    ......
}}


你的排序结果：'''


def compare_answer(answer_list):

    answers = ""

    for answer in answer_list:
        answers += answer + "\n"
    filled_text = COMPARE_PROMPT.format(query=QUERY, standard=STANDARD_ANSWER, answers=answers)
    ans = call_LLM(prompt=filled_text, LLM_type="Silicon", model_name="Pro/deepseek-ai/DeepSeek-V3", json_output=True)
    return ans


def compare_answers_3():

    uni_A = "回答者: 小哈" + "\n" + UNIRAG_ANSWER + "\n"
    light_A = "回答者: 莱特" + "\n" + LIGHTRAG_ANSWER + "\n"
    graph_A = "回答者: 格拉图" + "\n" + GRAPHRAG_ANSWER + "\n"

    answers_list = []
    answers_list.append([uni_A, light_A, graph_A])
    answers_list.append([uni_A, graph_A, light_A])
    answers_list.append([light_A, uni_A, graph_A])
    answers_list.append([light_A, graph_A, uni_A])
    answers_list.append([graph_A, uni_A, light_A])
    answers_list.append([graph_A, light_A, uni_A])


    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = []
        for answer_list in answers_list:
            future = executor.submit(compare_answer, answer_list)
            futures.append(future)

        results = []

        for future in as_completed(futures):
            try:
                result = future.result()  # 获取任务的返回结果
                results.append(result)
            except Exception as e:
                print(f"任务执行出错: {e}")

    for idx, res in enumerate(results):
        print(f"任务{idx + 1}的结果: {res}")


def compare_answers_2(u, l):

    uni_A = "回答者: 小哈" + "\n" + u + "\n"
    light_A = "回答者: 莱特" + "\n" + l + "\n"

    answers_list = []
    answers_list.append([uni_A, light_A])
    answers_list.append([light_A, uni_A])


    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = []
        for answer_list in answers_list:
            future = executor.submit(compare_answer, answer_list)
            futures.append(future)

        results = []

        for future in as_completed(futures):
            try:
                result = future.result()  # 获取任务的返回结果
                results.append(result)
            except Exception as e:
                print(f"任务执行出错: {e}")

    for idx, res in enumerate(results):
        print(f"任务{idx + 1}的结果: {res}")

    return results


if __name__ == '__main__':
    u = UNIRAG_ANSWER
    l = LIGHTRAG_ANSWER
    compare_answers_2(u, l)




