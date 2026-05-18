from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.middleware.performance import PerformanceMiddleware
from app.routes import all_routes
import uvicorn

app = FastAPI(
    title="OpenAI Integration API",
    description="Receive messages and images, and return responses from the OpenAI API.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(PerformanceMiddleware)

for router in all_routes:
    app.include_router(router)

def start():
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
