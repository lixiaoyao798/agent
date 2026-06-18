import asyncio
from typing import TypedDict, Annotated
import chromadb
from openai import AsyncOpenAI
# 引入 LangGraph 的消息合并机制和内存记忆库
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# ==========================================
# 1. 预热本地向量数据库（把文本塞进书架）
# ==========================================
print("📦 正在读取 knowledge.txt 并初始化本地向量数据库...")

# 读取你刚才创建的文本文件
with open("knowledge.txt", "r", encoding="utf-8") as f:
    knowledge_text = f.read()

# 初始化一个纯内存的 Chroma 客户端（程序关闭后自动清空，最适合新手测试）
chroma_client = chromadb.Client()
# 创建一个叫 "company_knowledge" 的书架
collection = chroma_client.get_or_create_collection(name="company_knowledge")

# 把你的文本存进去（Chroma 会自动在本地把文本变成向量，完全免费）
collection.add(
    documents=[knowledge_text],
    ids=["doc_001"]
)
print("✅ 知识库数据向量化完毕，随时可以检索！\n")


# ==========================================
# 2. 定义“表单” (State)
# ==========================================
class AgentState(TypedDict):
    # Annotated[list, add_messages] 是 LangGraph 的精髓
    # 它代表这个 messages 列表不是被直接覆盖的，而是新消息会自动“追加（Append）”到后面
    messages: Annotated[list, add_messages]


# 初始化大模型客户端
client = AsyncOpenAI(
    api_key="sk-348d5f03a14e4bd380be0324edca2a45",  # 📝 替换为你自己的 API Key
    base_url="https://api.deepseek.com/v1"
)

# ==========================================
# 3. 定义“RAG + 记忆”的核心节点（角色映射终极修复版）
# ==========================================
async def rag_chat_node(state: AgentState):
    print("🔍 [Agent 节点] 收到用户提问，正在检索知识库...")
    
    # 1. 拿到用户刚刚说的那句话
    user_latest_message = state["messages"][-1].content
    
    # 2. 去向量数据库里“翻书”
    rag_results = collection.query(
        query_texts=[user_latest_message],
        n_results=1
    )
    
    retrieved_context = ""
    if rag_results and rag_results["documents"]:
        retrieved_context = rag_results["documents"][0][0]
        print(f"📖 [检索成功] 找到相关参考资料：'{retrieved_context}'")

    # 3. 构造系统提示词
    system_prompt = (
        "你是一个拥有企业内部知识库的智能助理。\n"
        "请结合以下参考资料来回答用户的问题。如果问题与资料无关，请用你已有的知识回答。\n"
        f"【参考资料】：{retrieved_context}"
    )

    openai_messages = [{"role": "system", "content": system_prompt}]
    
    # 🎯 【核心修复】定义标准的角色翻译字典
    # 甭管你框架叫什么，到我这里统一翻译成大模型认识的官方普通话
    role_mapping = {
        "human": "user",
        "user": "user",
        "ai": "assistant",
        "assistant": "assistant",
        "system": "system",
        "tool": "tool"
    }
    
    # 4. 遍历历史消息，进行严格的数据清洗
    for msg in state["messages"]:
        if hasattr(msg, "type"):  # 如果是 LangGraph 对象
            raw_role = msg.type
            content = msg.content
        elif isinstance(msg, dict):  # 如果是普通字典
            raw_role = msg.get("role", "user")
            content = msg.get("content", "")
        else:
            continue
            
        # 安全地获取映射后的角色，如果找不到就默认用 user 兜底
        openai_role = role_mapping.get(raw_role, "user")
        openai_messages.append({"role": openai_role, "content": content})

    # 5. 调用大模型
    response = await client.chat.completions.create(
        model="deepseek-chat",
        messages=openai_messages
    )
    
    ai_reply = response.choices[0].message.content
    
    # 6. 返回回复内容
    return {"messages": [{"role": "assistant", "content": ai_reply}]}
# ==========================================
# 4. 编排流水线并挂载记忆芯片
# ==========================================
workflow = StateGraph(AgentState)
workflow.add_node("rag_chat_agent", rag_chat_node)
workflow.add_edge(START, "rag_chat_agent")
workflow.add_edge("rag_chat_agent", END)

# 💡 亮点：实例化一个内存记忆芯片（Checkpointer）
memory_chip = MemorySaver()

# 编译图的时候，把记忆芯片塞给系统
app = workflow.compile(checkpointer=memory_chip)


# ==========================================
# 5. 模拟多轮对话测试（见证奇迹的时刻）
# ==========================================
async def main():
    # 📝 工业界核心概念：Thread ID（线索ID/对话内容ID）
    # 只要 thread_id 相同，LangGraph 就会自动读取上一次的聊天历史
    config = {"configurable": {"thread_id": "user_session_999"}}

    # ---- 第一轮对话：测试知识库（RAG） ----
    print("💬 --- 第一轮对话 ---")
    input_1 = {"messages": [{"role": "user", "content": "请问2026年针对程序员调休的新规定是什么？"}]}
    output_1 = await app.ainvoke(input_1, config=config) # 传入 config 保持记忆
    print(f"👉 AI 回复: {output_1['messages'][-1].content}\n")

    # ---- 第二轮对话：测试长期记忆（Memory） ----
    print("💬 --- 第二轮对话 ---")
    # 注意：这句话里完全没有提“调休”或者“程序员”，如果它能答对，说明它记住了上一轮的对话
    input_2 = {"messages": [{"role": "user", "content": "如果违反了这个规定，公司会被罚款多少钱来着？"}]}
    output_2 = await app.ainvoke(input_2, config=config)
    print(f"👉 AI 回复: {output_2['messages'][-1].content}\n")

if __name__ == "__main__":
    asyncio.run(main())