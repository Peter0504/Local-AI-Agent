from gui_agent.config import load_config
from gui_agent.agent import build_agent

def main():
    cfg = load_config()

    print("Local GUI Agent")
    print("Enter a task, or type 'exit' to quit.")

    while True:
        task = input("\nYou > ").strip()

        if task.lower() in {"exit", "quit"}:
            break

        if not task:
            continue

        try:
            agent = build_agent(cfg)
            print(f"Executing: {task}")

            result = agent.run(task)

            print(f"Status: {result.status}")
            print(f"Steps: {result.steps}")
            print(f"Duration: {result.seconds}s")
            print(f"Log: {result.session_dir}")

        except KeyboardInterrupt:
            print("\nInterrupted.")
            break

        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()