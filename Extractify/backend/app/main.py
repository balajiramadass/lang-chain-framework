
from fastapi import FastAPI, HTTPException
from app.api.routes import router
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Extractify")

app.include_router(router, prefix="/api")
