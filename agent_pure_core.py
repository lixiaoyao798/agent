import asyncio
import json
from openai import AsyncOpenAI

# ==========================================
# 第一步：定义本地的物理工具（真正的 Python 函数）
# ==========================================
async def get_current_weather(city: str) -> str:
    """模拟一个天气查询工具。真实业务中这里可以是查数据库或调用第三方API"""
    print(f" LOG: [工具执行中...] 正在帮您查询 {city} 的真实天气...")
    if "北京" in city:
        return json.dumps({"temperature": "26°C", "condition": "晴朗", "humidity": "45%"})
    elif "上海" in city:
        return json.dumps({"temperature": "30°C", "condition": "多云", "humidity": "70%"})
    else:
        return json.dumps({"temperature": "15°C", "condition": "未知", "humidity": "未知"})


# ==========================================
# 第二步：将工具包装成大模型能看懂的 JSON Schema 格式
# ==========================================
tools_definition = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "如果你需要查询某个城市的当前天气，请调用此工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "需要查询天气的城市名称，例如：北京、上海。",
                    }
                },
                "required": ["city"],
            },
        },
    }
]


# ==========================================
# 第三步：核心 Agent 交互闭环回路
# ==========================================
async def run_agent(user_prompt: str):
    # 1. 初始化客户端（此处以配置 DeepSeek 银河系性价比API 为例，可换成 OpenAI）
    client = AsyncOpenAI(
        api_key="sk-348d5f03a14e4bd380be0324edca2a45",  # 📝 替换为你自己的 API Key
        base_url="https://api.deepseek.com/v1"  # 📝 如果用 OpenAI 请换成官方地址
    )

    # 2. 构建多轮对话的“记忆上下文”数组
    messages = [
        {"role": "system", "content": "你是一个全能的智能助手。你可以使用工具来回答问题。"},
        {"role": "user", "content": user_prompt}
    ]

    print(f"🙋 用户提问: '{user_prompt}'\n")

    # -------------- 第一次调用大模型（把问题和工具有一并送入） --------------
    print("🤖 第一次投递给 LLM...")
    response = await client.chat.completions.create(
        model="deepseek-chat",  # 或 gpt-4o 等支持 Function Calling 的模型
        messages=messages,
        tools=tools_definition,
        tool_choice="auto"       # 让大模型自己判断是否需要用工具
    )

    response_message = response.choices[0].message
    
    # 将模型的第一次回复（包含它想调用的工具信息）强行塞进记忆中，保证上下文连续
    messages.append(response_message)

    # 3. 核心判断：大模型是否下达了“调用工具”的指令？
    tool_calls = response_message.tool_calls
    
    if tool_calls:
        print("🎯 大模型判断：【需要调用外部工具！】")
        
        # 4. 遍历大模型要求调用的每一个工具（有时候它会同时调用多个）
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            #  正确的代码（直接读取 arguments 即可）
            function_args = json.loads(tool_call.function.arguments)
            
            print(f"🧩 模型发出的指令：调用函数 [{function_name}]，参数是: {function_args}")

            # 5. 根据模型给的名字，在本地匹配并执行真正的 Python 函数
            if function_name == "get_current_weather":
                # 提取大模型从文本中抽离出来的参数值
                city_arg = function_args.get("city")
                # 执行本地异步函数，拿到真实结果
                tool_output = await get_current_weather(city=city_arg)
                
                print(f"⚙️ 本地物理工具返回的结果: {tool_output}")

                # 6. 【关键一步】把工具执行的结果包装成 tool 角色，再塞回记忆数组
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,  # 必须带上这个ID，大模型才知道这结果对应哪个指令
                    "name": function_name,
                    "content": tool_output
                })

        # -------------- 第二次调用大模型（让它看着工具的结果说人话） --------------
        print("\n🤖 第二次投递给 LLM（带上工具返回的数据）...")
        final_response = await client.chat.completions.create(
            model="deepseek-chat",
            messages=messages # 此时的 messages 已经包含了：问题 + 模型的工具意图 + 工具真实结果
        )
        
        print(f"\n🎉 Agent 最终完美回复: \n👉 {final_response.choices[0].message.content}")

    else:
        # 如果大模型觉得不需要调工具，直接输出它说的话
        print(f"\n🎉 Agent 直接回复(无需工具): \n👉 {response_message.content}")


# ==========================================
# 启动异步主函数
# ==========================================
if __name__ == "__main__":
    # 测试场景 A：需要调工具的场景
    asyncio.run(run_agent("请问现在北京的天气怎么样？"))
    
    print("\n" + "="*50 + "\n")
    
    # 测试场景 B：不需要调工具的场景
    # asyncio.run(run_agent("你好，请帮我写一首关于程序员的搞笑打油诗。"))
import asyncio
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from openai import AsyncOpenAI





# ==========================================
# 1. 定义“表单” (State)
# ==========================================
class PipelineState(TypedDict):
    idea: str         # 初始点子
    joke: str         # 扩写员写的段子
    review: str       # 评委的意见 (PASS 或 REJECT)
    retry_count: int  # 💡 亮点：记录被退稿修改了多少次，防止无限死循环

# 初始化大模型客户端
client = AsyncOpenAI(
    api_key="sk-348d5f03a14e4bd380be0324edca2a45",  # 📝 替换为你自己的 API Key
    base_url="https://api.deepseek.com/v1"
)

# ==========================================
# 2. 定义“任务框” (Nodes)
# ==========================================

# 节点 A：扩写员（如果被退稿了，他会看着评委的意见重新改）
async def expander_node(state: PipelineState):
    user_idea = state["idea"]
    current_joke = state.get("joke", "")
    past_review = state.get("review", "")
    
    # 初始化或增加重试计数
    current_count = state.get("retry_count", 0)
    
    # 构造 Prompt：如果是第一次写，正常写；如果是被退稿，严厉要求他对照意见修改
    if current_count == 0:
        prompt = f"请把这个点子扩写成一段100字以内的幽默段子：{user_idea}"
        print(f"⚙️ [写手节点] 收到新任务，开始创作初稿...")
    else:
        prompt = f"你刚才写的段子被评委退稿了！\n原稿：{current_joke}\n评委退稿意见：{past_review}\n请根据评委意见重新修改，必须写出一版更好的段子！"
        print(f"⚙️ [写手节点] 收到退稿意见，开始进行第 {current_count} 次修改...")

    response = await client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return {
        "joke": response.choices[0].message.content,
        "retry_count": current_count + 1 # 每次执行完，计数器+1
    }


# 节点 B：挑剔的评委（负责打分并给出退稿原因）
async def judge_node(state: PipelineState):
    current_joke = state["joke"]
    print("🕵️ [评委节点] 正在严格审查稿件...")
    
    prompt = (
        "你是一个极其严格、刻薄的脱口秀评委。请审查下面这段话。\n"
        f"稿件内容：{current_joke}\n\n"
        "【审查规则】\n"
        "1. 如果你觉得这段话不够好笑、有逻辑漏洞，必须回复：REJECT | [在这里写下你的具体退稿原因]\n"
        "2. 如果你觉得写得非常完美，无可挑剔，必须回复：PASS\n"
        "注意：严禁脱离这个格式！"
    )
    
    response = await client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}]
    )
    
    review_result = response.choices[0].message.content.strip()
    print(f"🕵️ [评委节点] 审查完毕，判定结果为: {review_result}")
    
    return {"review": review_result}


# ==========================================
# 3. 定义“红绿灯控制室” (Routing Function)
# ==========================================
def route_after_judge(state: PipelineState):
    review = state["review"]
    count = state["retry_count"]
    
    # 兜底机制：如果修改了3次还不合格，强行放行，防止无限循环烧Token
    if count >= 3:
        print("🚨 [红绿灯] 已达到最大修改次数（3次），触发工程兜底，强行放行通车！")
        return "go_to_end"

    # 根据评委回复的关键词判定走向
    if "PASS" in review.upper():
        print("🟢 [红绿灯] 评委亮绿灯，流程走向终点。")
        return "go_to_end"
    else:
        print("🔴 [红绿灯] 评委亮红灯（退稿），命令写手重新修改！\n")
        return "retry"


# ==========================================
# 4. 编排流水线（画闭环流程图）
# ==========================================
workflow = StateGraph(PipelineState)

# 挂载节点
workflow.add_node("expander_agent", expander_node)
workflow.add_node("judge_agent", judge_node)

# 连线
workflow.add_edge(START, "expander_agent")               # 起点 ➡️ 写手
workflow.add_edge("expander_agent", "judge_agent")       # 写手 ➡️ 评委

# 挂载智能条件边（红绿灯）
workflow.add_conditional_edges(
    "judge_agent",              # 从评委节点出发
    route_after_judge,          # 由判定函数决定去哪
    {
        "go_to_end": END,                # 如果返回 "go_to_end"，去终点
        "retry": "expander_agent"        # 如果返回 "retry"，打回到写手节点，形成闭环！
    }
)

# 编译生效
app = workflow.compile()


# ==========================================
# 5. 启动测试
# ==========================================
async def main():
    initial_input = {
        "idea": "程序员去相亲，结果本能地把对方当成 Bug 给 Debug 了",
        "retry_count": 0
    }
    
    print("🚀 自动化闭环流水线正式启动...\n")
    final_output = await app.ainvoke(initial_input)
    
    print("\n================ ✨ 最终流水线完美产物 ✨ ================")
    print(f"【最终版本段子】:\n{final_output['joke']}\n")
    print(f"【评委最终留下的评语】:\n{final_output['review']}")
    print(f"【总共交锋轮次】: {final_output['retry_count']} 轮")

if __name__ == "__main__":
    asyncio.run(main())