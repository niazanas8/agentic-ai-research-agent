def input_guardrail(user_input: str) -> bool:
    blocked_words = ["hack", "steal", "delete all", "password"]

    for word in blocked_words:
        if word in user_input.lower():
            print("🤬 The user input contains blocked word: {word}")
            return False

    return True