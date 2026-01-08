from agent import csv_agent

def main():
    print("=" * 50)
    print("欢迎使用 Titanic 数据分析助手！")
    print("输入 '退出' 或 'exit' 结束对话")
    print("=" * 50)

    while True:
        user_input = input("\n你：")

        # 是否是退出指令
        if user_input.lower() in ['退出', 'exit', 'q', 'quit']:
            print("再见。")
            break
            
        # 调用agent
        response = csv_agent.invoke({"messages": [("user", user_input)]})
        print(f"\nAI: {response['messages'][-1].content}")

if __name__ == '__main__':
    main()