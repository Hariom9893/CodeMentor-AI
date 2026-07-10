from fastapi import FastAPI

app = FastAPI()


@app.get("/")
def home():
    return {
        "message": "CodeMentor AI Backend Running 🚀"
    }