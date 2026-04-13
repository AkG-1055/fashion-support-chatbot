import pickle
import random

# Load model
with open("chatbot_model.pkl", "rb") as f:
    data = pickle.load(f)

model = data["model"]
vectorizer = data["vectorizer"]
intents = data["intents"]

def get_response(user_input):
    X = vectorizer.transform([user_input])
    predicted_tag = model.predict(X)[0]

    for intent in intents:
        if intent["tag"] == predicted_tag:
            return random.choice(intent["responses"])

    return "Sorry, I didn't understand that."

if __name__ == "__main__":
    print("Chatbot is ready. Type 'quit' to stop.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "quit":
            print("Bot: Goodbye!")
            break
        response = get_response(user_input)
        print("Bot:", response)