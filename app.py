
from assistant import generate_answer

print("\n====================================")
print("         PERSONAL AI SLM")
print("====================================")

print("Welcome to your Personal AI!")
print("Ask anything about yourself.")
print("Type 'exit' to stop.")

while True:

    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        print("\nPersonal AI stopped.")
        break

    if not question:
        continue

    answer = generate_answer(question)

    print("\nPersonal AI:", answer)
