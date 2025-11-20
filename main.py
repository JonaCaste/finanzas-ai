import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Importamos la clase (y el router)
from tools.RagAgentService import RagAgentService
from router.routes import api_router 


# Gemini
# --- LIFESPAN (Ciclo de Vida) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n⏳ Inicializando RAG Singleton...")
    
    load_dotenv()
    KEY = os.getenv('GEMINI_API_KEY')
    PATH = "./context_files"
    
    try:
        # AL INSTANCIARLO AQUÍ, SE CREA EL SINGLETON Y SE GUARDAN LOS DATOS
        # No necesitamos guardar el resultado en una variable global del main,
        # porque la propia clase RagAgentService ya lo guardó en 'RagAgentService._instance'
        RagAgentService(KEY, PATH)
        
        print("✅ RAG Inicializado y listo.")
    except Exception as e:
        print(f"❌ Error iniciando RAG: {e}")
        raise e
        
    yield # La aplicación corre aquí
    
    print("Apagando aplicación...")

app = FastAPI(lifespan=lifespan)
# app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"Hello": "World", "Status": "RAG Ready"}

app.include_router(api_router, prefix="/api")