from langchain_openai import ChatOpenAI
from tools import data_summary, draw_distribution, train_model, predict
from langgraph.prebuilt import create_react_agent
import os
from dotenv import load_dotenv

def _print_tool_calls(response):
    for msg in response["messages"]:
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(msg.tool_calls)
            break
        
load_dotenv()

llm = ChatOpenAI(
    model="deepseek/deepseek-chat",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0
)

csv_agent = create_react_agent(model=llm, tools=[data_summary, draw_distribution, train_model, predict])

if __name__ == '__main__':
    response = csv_agent.invoke({"messages": [("user", "请帮我统计一下数据的基本信息")]})
    _print_tool_calls(response)
    print(response["messages"][-1].content)
    print("--" * 100)

    response = csv_agent.invoke({"messages": [("user", "请帮我画出 Survived 这一列的数据分布")]})
    _print_tool_calls(response)
    print(response["messages"][-1].content)
    print("--" * 100)

    response = csv_agent.invoke({"messages": [("user", "请帮我画出 Age 这一列的数据分布")]})
    _print_tool_calls(response)
    print(response["messages"][-1].content)
    print("--" * 100)

    response = csv_agent.invoke({"messages": [("user", "请帮我训练一下预测 survived 这一列的模型。")]})
    _print_tool_calls(response)
    print(response["messages"][-1].content)
    print("--" * 100)

    response = csv_agent.invoke({"messages": [("user", "请帮我预测一下一个 25 岁的女性，一等舱，票价 100，船舱号 C85，没有同行家属，是否能在泰坦尼克号上存活？")]})
    _print_tool_calls(response)
    print(response["messages"][-1].content)
    print("--" * 100)