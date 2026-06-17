from langchain_groq import ChatGroq

def get_model(task_type:str= "default"):
    if task_type == "Fast":
        return ChatGroq(
            model_name="llama-3.3-70b-versatile",
            max_tokens=100,
            temperature=0.1,
        )
    elif task_type == "strong":
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
