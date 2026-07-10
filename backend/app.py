from fastapi import FastAPI
from backend.routers.analyze import router

app = FastAPI()
app.title = "CodeMentor AI API"
app.version = "1.0.0"
app.include_router(router)

@app.get("/")
def home():
    return {
        "message": "CodeMentor AI Backend Running 🚀"
    }