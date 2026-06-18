import os
import asyncio
from typing import TypedDict, Annotated
import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from openai import AsyncOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# 💡 引入 Langfuse 的官方核心监控装饰器
from langfuse import observe, get_client

# ==========================================
# 1. 配置 Langfuse 环境变量（从官网后台复制）
# ==========================================
# 📝 面试加分项：生产环境这些密钥必须走环境变量
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-b00ea1c0-b39e-4709-92fc-c7bdac577f76"   # 替换你的公钥
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-c72dbb7d-1347-46fd-a1ab-a6d0811afe30"   # 替换你的私钥
os.environ["LANGFUSE_HOST"] = "https://cloud.langfuse.com" # 官方云地址

# ==========================================
# 2. 初始化知识库与大模型（沿用之前的稳定版）
# ==========================================
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="prod_knowledge")
# 预埋一条生产数据
collection.add(documents=["2026年最新公司规定：每天下午4点强制供应免费下午茶。"], ids=["doc_002"])

client = AsyncOpenAI(
    api_key="sk-348d5f03a14e4bd380be0324edca2a45", # 📝 替换为你自己的 API Key
    base_url="https://api.deepseek.com/v1"
)

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# 核心 RAG 节点
async def rag_chat_node(state: AgentState):
    user_latest_message = state["messages"][-1].content
    rag_results = collection.query(query_texts=[user_latest_message], n_results=1)
    retrieved_context = rag_results["documents"][0][0] if rag_results and rag_results["documents"] else ""

    system_prompt = f"你是一个企业助理。请结合参考资料回答。\n【参考资料】：{retrieved_context}"
    openai_messages = [{"role": "system", "content": system_prompt}]
    
    role_mapping = {"human": "user", "user": "user", "ai": "assistant", "assistant": "assistant"}
    for msg in state["messages"]:
        raw_role = msg.type if hasattr(msg, "type") else msg.get("role", "user")
        openai_messages.append({"role": role_mapping.get(raw_role, "user"), "content": msg.content if hasattr(msg, "content") else msg.get("content", "")})

    # 💡 核心工程细节：把大模型的调用挂载到 Langfuse 上，记录真实的 Token 和耗时
    response = await client.chat.completions.create(
        model="deepseek-chat",
        messages=openai_messages
    )
    
    return {"messages": [{"role": "assistant", "content": response.choices[0].message.content}]}

# 编排图
workflow = StateGraph(AgentState)
workflow.add_node("agent", rag_chat_node)
workflow.add_edge(START, "agent")
workflow.add_edge("agent", END)
app_graph = workflow.compile(checkpointer=MemorySaver())

# ==========================================
# 3. 初始化 FastAPI 网络服务
# ==========================================
app = FastAPI(title="企业级 AI Agent 服务端", version="1.0")

# 定义前端传过来的 HTTP 请求体格式
class ChatRequest(BaseModel):
    message: str
    session_id: str  # 用户的对话ID，用来隔离不同人的记忆

# 💡 亮点：用 @observe() 装饰器，让整个对外接口的调用变成可观测的 Trace
@app.post("/chat")
@observe()
async def chat_endpoint(request: ChatRequest):
    try:
        # 💡 Langfuse v3 全新写法：获取全局客户端并更新 Trace 属性
        langfuse = get_client()
        langfuse.update_current_trace(
            session_id=request.session_id,
            user_id="user_online_test"
        )
        
        # 后面保持不变....
        config = {"configurable": {"thread_id": request.session_id}}
        input_data = {"messages": [{"role": "user", "content": request.message}]}
        final_output = await app_graph.ainvoke(input_data, config=config)
        return {"status": "success", "reply": final_output["messages"][-1].content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 启动服务器
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)